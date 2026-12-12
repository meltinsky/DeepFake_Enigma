"""
Black-box (query-only) adversarial attacks.

The attacker never sees gradients, weights or logits: it talks to the model through an oracle that counts
every query and refuses to answer once the budget is spent.

    ScoreOracle.scores(x)   class probabilities [n, C]   -> score-based attacks (finite differences, NES)
    LabelOracle.labels(x)   predicted labels    [n]      -> decision-based attack (boundary attack)

Every image sent to the oracle counts as one query, whether it is sent alone or in a batch. Attack functions
take ONE image (float tensor [3, H, W] in [0, 1], whole multiples of 1/255) and the true label, and return a
dict with the adversarial image (also a whole multiple of 1/255, so it survives being saved as an 8-bit PNG),
the number of queries used and whether the attack reached a misclassification according to the oracle.

    finite_difference_attack   score-based; forward differences over a low-resolution grid of coordinates
    nes_attack                 score-based; natural evolution strategies with antithetic sampling
    boundary_attack            label-only; Brendel et al. (2018), started from any adversarial image

fd and nes keep the perturbation inside an L-infinity ball of radius epsilon. The boundary attack has no
epsilon: it keeps shrinking the L2 distance to the original; the runner reports how many of its examples
happen to fit inside the same L-infinity budget.
"""

import torch
import torch.nn.functional as F


class BudgetExhausted(RuntimeError):
    """Raised when an attack tries to send more queries than the oracle's budget allows."""


class _Oracle:
    def __init__(self, probability_fn, max_queries, chunk_size=25):
        """probability_fn(x [n, 3, H, W] in [0, 1]) -> class probabilities [n, C]; used under no_grad."""
        if max_queries < 1:
            raise ValueError("max_queries must be at least 1.")
        self._probability_fn = probability_fn
        self.max_queries = int(max_queries)
        self.chunk_size = int(chunk_size)
        self.queries = 0

    @property
    def remaining(self):
        return self.max_queries - self.queries

    def _run(self, x):
        n = x.shape[0]
        if n > self.remaining:
            raise BudgetExhausted(f"{n} queries requested, {self.remaining} left in the budget.")
        self.queries += n
        with torch.no_grad():
            parts = [self._probability_fn(x[s:s + self.chunk_size]) for s in range(0, n, self.chunk_size)]
        return torch.cat(parts)


class ScoreOracle(_Oracle):
    """Returns the class probabilities (what a prediction API with confidence scores would return)."""

    def scores(self, x):
        return self._run(x)


class LabelOracle(_Oracle):
    """Returns only the predicted label (the model's hard decision)."""

    def labels(self, x):
        return self._run(x).argmax(dim=1)


# =========================================================
# HELPERS
# =========================================================

def quantize(x):
    """Round to the 8-bit grid, so every candidate is an image that can really be saved and re-read."""
    return torch.round(x.clamp(0.0, 1.0) * 255.0) / 255.0


def upsample(low, size):
    """[n, 3, r, r] -> [n, 3, H, W] by nearest-neighbour (each coordinate controls one block of pixels)."""
    return F.interpolate(low, size=size, mode="nearest")


def margin(probs, label):
    """
    log(best wrong-class probability) - log(true-class probability): larger = closer to being fooled.
    Returned as a float64 CPU tensor (Apple GPUs have no float64, and the values are tiny differences of logs).
    """
    probs = probs.detach().cpu().double().clamp_min(1e-30)
    true = probs[:, label]
    other = torch.cat([probs[:, :label], probs[:, label + 1:]], dim=1).amax(dim=1)
    return torch.log(other) - torch.log(true)


def _result(adv, oracle, success, iterations, **extra):
    return {"adv": adv, "queries": oracle.queries, "success": bool(success), "iterations": iterations,
            "queries_to_success": oracle.queries if success else None, **extra}


# =========================================================
# 1. FINITE DIFFERENCES (score-based)
# =========================================================

def finite_difference_attack(oracle, image, label, epsilon, generator_seed, *, attack_resolution=16,
                             block_size=96, probe=2 / 255, step_fraction=1.0):
    """
    Block-coordinate finite differences.

    The perturbation lives on a 3 x r x r grid (r = attack_resolution; each coordinate moves a whole block of
    pixels), because estimating a full-resolution gradient needs one or two queries per pixel. Each iteration
        1. probes `block_size` coordinates, one query each (forward difference of the log-odds margin),
        2. moves every probed coordinate by step_fraction * epsilon in the direction that raises the margin
           (clipped to [-epsilon, epsilon]),
        3. spends one query on the new image: it is both the success check and the next baseline.
    The coordinates are visited in a random order that is reshuffled when all have been probed, so with the
    default 768 coordinates and 1000 queries about one full sweep fits in the budget.
    """
    device = image.device
    channels, height, width = image.shape
    r = int(attack_resolution)
    dim = channels * r * r
    gen = torch.Generator(device="cpu").manual_seed(int(generator_seed))
    step = step_fraction * epsilon

    x0 = image.unsqueeze(0)
    delta = torch.zeros(dim, device=device)

    def compose(d):
        return quantize(x0 + upsample(d.reshape(-1, channels, r, r), (height, width)))

    if oracle.remaining < 1:
        return _result(x0[0], oracle, False, 0)
    probs = oracle.scores(x0)
    if probs.argmax(dim=1).item() != label:
        return _result(x0[0], oracle, True, 0)
    base = margin(probs, label)[0].item()

    adv = x0
    order = torch.randperm(dim, generator=gen)
    cursor = 0
    iterations = 0

    while oracle.remaining >= 2:
        block = min(int(block_size), oracle.remaining - 1, dim)
        if cursor + block > dim:
            order = torch.randperm(dim, generator=gen)
            cursor = 0
        coords = order[cursor:cursor + block].to(device)
        cursor += block

        basis = torch.zeros(block, dim, device=device)
        basis[torch.arange(block, device=device), coords] = probe
        probes = compose(delta.unsqueeze(0) + basis)
        gradient = ((margin(oracle.scores(probes), label) - base) / probe).to(device=device, dtype=torch.float32)

        delta[coords] = (delta[coords] + step * torch.sign(gradient)).clamp(-epsilon, epsilon)

        adv = compose(delta.unsqueeze(0))
        probs = oracle.scores(adv)
        iterations += 1
        if probs.argmax(dim=1).item() != label:
            return _result(adv[0], oracle, True, iterations)
        base = margin(probs, label)[0].item()

    return _result(adv[0], oracle, False, iterations)


# =========================================================
# 2. NES (score-based)
# =========================================================

def nes_attack(oracle, image, label, epsilon, generator_seed, *, population=10, sigma=0.001, step=2 / 255,
               noise_resolution=64, momentum=0.0):
    """
    Natural evolution strategies with antithetic sampling (Ilyas et al., 2018).

    Each iteration draws `population` Gaussian directions u_i (on a noise_resolution grid, upsampled), queries the
    margin at x + sigma*u_i and x - sigma*u_i (2 * population queries), estimates the gradient
        g = 1 / (2 * population * sigma) * sum_i (f(x + sigma*u_i) - f(x - sigma*u_i)) * u_i
    and takes a signed step of size `step`, projected on the L-infinity ball of radius epsilon. One more query
    checks the new image.
    """
    device = image.device
    channels, height, width = image.shape
    r = int(noise_resolution)
    gen = torch.Generator(device="cpu").manual_seed(int(generator_seed))     # CPU: same noise on every device
    population = int(population)

    x0 = image.unsqueeze(0)
    delta = torch.zeros_like(x0)

    if oracle.remaining < 1:
        return _result(x0[0], oracle, False, 0)
    if oracle.scores(x0).argmax(dim=1).item() != label:
        return _result(x0[0], oracle, True, 0)

    adv = x0
    velocity = torch.zeros_like(x0)
    iterations = 0

    while oracle.remaining >= 2 * population + 1:
        noise = upsample(torch.randn(population, channels, r, r, generator=gen).to(device), (height, width))
        plus = (adv + sigma * noise).clamp(0.0, 1.0)
        minus = (adv - sigma * noise).clamp(0.0, 1.0)
        scores = margin(oracle.scores(torch.cat([plus, minus])), label)
        difference = (scores[:population] - scores[population:]).to(device=device, dtype=torch.float32).view(-1, 1, 1, 1)
        estimate = (difference * noise).sum(dim=0, keepdim=True) / (2.0 * population * sigma)

        velocity = momentum * velocity + estimate
        delta = (delta + step * torch.sign(velocity)).clamp(-epsilon, epsilon)
        adv = quantize(x0 + delta)
        delta = adv - x0                                  # keep delta equal to what was really queried

        probs = oracle.scores(adv)
        iterations += 1
        if probs.argmax(dim=1).item() != label:
            return _result(adv[0], oracle, True, iterations)

    return _result(adv[0], oracle, False, iterations)


# =========================================================
# 3. BOUNDARY ATTACK (decision-based)
# =========================================================

def boundary_attack(oracle, image, label, init_candidates, generator_seed, *, spherical_step=0.01,
                    source_step=0.01, step_adaptation=1.5, adapt_window=30, init_tries=20,
                    binary_search_steps=10):
    """
    Boundary attack (Brendel et al., 2018), untargeted, using hard labels only.

    1. Starting point: the first of `init_tries` candidates that the oracle labels wrongly. Candidates alternate
       between the given images (normally correctly classified images of the other class) and uniform noise.
    2. A binary search along the line to the original image moves that point onto the decision boundary.
    3. Each iteration proposes a random step on the sphere around the original image (orthogonal to the
       direction towards it), then a small step towards the original. Both candidates are sent to the oracle
       (2 queries); the second is kept if it is still misclassified. The two relative step sizes are adapted to
       the observed acceptance rates every `adapt_window` iterations.
    All candidates are on the 8-bit grid.
    """
    device = image.device
    _, height, width = image.shape
    gen = torch.Generator(device="cpu").manual_seed(int(generator_seed))
    x0 = image.unsqueeze(0)

    adv = None
    tries = 0
    pool = list(init_candidates)
    while tries < init_tries and oracle.remaining > 0:
        if pool and tries % 2 == 0:
            candidate = pool[(tries // 2) % len(pool)].unsqueeze(0)
        else:
            candidate = quantize(torch.rand(x0.shape, generator=gen).to(device))
        tries += 1
        if oracle.labels(candidate).item() != label:
            adv = candidate
            break
    if adv is None:
        return _result(x0[0], oracle, False, 0, stage="init")

    start, low, high = adv, 0.0, 1.0
    for _ in range(int(binary_search_steps)):
        if oracle.remaining < 1:
            break
        mid = (low + high) / 2.0
        candidate = quantize((1.0 - mid) * x0 + mid * start)
        if oracle.labels(candidate).item() != label:
            high, adv = mid, candidate
        else:
            low = mid

    spherical_hits, step_hits, attempts = [], [], 0
    iterations = 0

    while oracle.remaining >= 2:
        direction = x0 - adv
        distance = direction.norm()
        if distance.item() == 0.0:
            break
        unit = direction / distance

        eta = torch.randn(x0.shape, generator=gen).to(device)
        eta = eta / eta.norm() * spherical_step * distance
        eta = eta - (eta * unit).sum() * unit                       # orthogonal to the direction to x0
        eta = eta / eta.norm().clamp_min(1e-12) * spherical_step * distance

        moved = adv + eta
        offset = moved - x0
        moved = x0 + offset * (distance / offset.norm().clamp_min(1e-12))   # back onto the sphere around x0
        spherical = quantize(moved)
        candidate = quantize(moved + source_step * (x0 - moved))

        labels = oracle.labels(torch.cat([spherical, candidate]))
        spherical_ok, step_ok = labels[0].item() != label, labels[1].item() != label
        iterations += 1
        attempts += 1

        if step_ok and (x0 - candidate).norm() < distance:
            adv = candidate
        spherical_hits.append(spherical_ok)
        if spherical_ok:
            step_hits.append(step_ok)

        if attempts % int(adapt_window) == 0:
            spherical_rate = sum(spherical_hits) / len(spherical_hits)
            if spherical_rate > 0.5:
                spherical_step = min(spherical_step * step_adaptation, 0.5)
            elif spherical_rate < 0.2:
                spherical_step = max(spherical_step / step_adaptation, 1e-6)
            if step_hits:
                step_rate = sum(step_hits) / len(step_hits)
                if step_rate > 0.25:
                    source_step = min(source_step * step_adaptation, 0.5)
                elif step_rate < 0.1:
                    source_step = max(source_step / step_adaptation, 1e-6)
            spherical_hits, step_hits = [], []

    return _result(adv[0], oracle, True, iterations, stage="refine")
