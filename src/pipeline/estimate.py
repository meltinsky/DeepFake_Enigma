"""
Time estimate of the overnight pipeline, measured on THIS machine before you start it.

    python -m src.pipeline.estimate                        # measure and print the plan (ResNet50)
    python -m src.pipeline.estimate --models all           # ResNet50 and ViT-B/16
    python -m src.pipeline.estimate --budget-hours 10      # also say whether it fits into 10 hours (exit code 3 if not)
    python -m src.pipeline.run_all --budget-hours 10       # same check, then the pipeline starts

What is measured (a few minutes in total, nothing is written except results/pipeline/estimate.json):
  * per architecture: time of a training step at the batch size of the hardware profile (plain and adversarial
    training), inference and gradient throughput, latency of a forward pass of 1, 2, 20 and one query batch;
  * speed of the data loader with the real augmentations (Gaussian noise, AugMix): an epoch takes the slower of the two;
  * image loading speed and the time of each corruption on a few real images.
A batch size that does not fit into GPU memory is reported here instead of failing at night. Everything else is
computed from the dataset size and the settings in configs/.

Training time is a range. Training ends at the time limit or on a plateau, never earlier than min_epochs and
min_minutes: `low` = that minimum, `expected` = `assumed_plateau_epochs` epochs (configs/pipeline.yaml, `estimate:`),
`high` = the time limit plus one epoch (the limit is checked at the start of an epoch). Steps run one after another, so
the totals are sums. The estimate also feeds the time left shown by src.pipeline.status.
"""

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import time
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.nn as nn

from src.data.datasets import get_dataloaders
from src.models.factory import create_model
from src.pipeline.run_all import MODEL_GROUPS, STATE_PATH, PipelineState, build_steps, selected_architectures
from src.pipeline.status import ESTIMATE_JSON
from src.training.experiment import read_training_state
from src.training.trainer import make_grad_scaler
from src.utils.config import load_yaml
from src.utils.hardware import autocast_ctx, describe, get_profile, select_device, set_profile, synchronize
from src.utils.io import discover_images
from src.utils.paths import CONFIGS_DIR, DATASET_ROOT, MODELS_DIR

ARCH_HEAD_DROPOUT = {"resnet50": 0.3, "vit_b_16": None}


def format_hours(seconds):
    return f"{seconds / 3600:6.2f} h"


def time_call(fn, device, warmup=2, iterations=5):
    for _ in range(warmup):
        fn()
    synchronize(device)
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    synchronize(device)
    return (time.perf_counter() - started) / iterations


def is_oom(exc):
    return "out of memory" in str(exc).lower()


# =========================================================
# MEASUREMENTS
# =========================================================

def measure_training_step(arch, batch, device, profile, adversarial_cfg=None, iterations=5):
    """Seconds per optimizer step at `batch` images (None = does not fit into memory)."""
    model = create_model(arch, False, 1, ARCH_HEAD_DROPOUT[arch], image_size=256).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    use_amp = bool(profile["amp"]) and device.type == "cuda"
    scaler = make_grad_scaler(use_amp and profile["amp_dtype"] == "float16")
    images = torch.randn(batch, 3, 256, 256, device=device)
    labels = torch.randint(0, 2, (batch,), device=device)
    criterion = nn.BCEWithLogitsLoss()

    batch_fn = None
    if adversarial_cfg:
        from src.data.transforms import NORM_PRESETS
        from src.defenses.adversarial_training import build_adversarial_batch_fn

        mean, std = NORM_PRESETS["imagenet"]
        batch_fn = build_adversarial_batch_fn(model, adversarial_cfg, mean, std, 1)

    def step():
        data = batch_fn(images, labels) if batch_fn else images
        optimizer.zero_grad()
        with autocast_ctx(device, use_amp, profile["amp_dtype"]):
            loss = criterion(model(data), labels.float().unsqueeze(1))
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    try:
        return time_call(step, device, 2, iterations)
    except RuntimeError as exc:
        if is_oom(exc):
            return None
        raise
    finally:
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()


def measure_loader(data_cfg, batch, workers, batches=10):
    """(seconds per batch of the training data loader, number of training images)."""
    train_loader, _ = get_dataloaders({**data_cfg, "batch_size": batch, "num_workers": workers}, seed=0)
    iterator = iter(train_loader)
    next(iterator)
    started = time.perf_counter()
    for _ in range(batches):
        next(iterator)
    seconds = (time.perf_counter() - started) / batches
    count = len(train_loader.dataset)
    del iterator, train_loader
    return seconds, count


def measure_inference(arch, device, batch, query_batch):
    """Throughputs (images / s) and latencies (s) of an evaluation-mode model."""
    model = create_model(arch, False, 1, ARCH_HEAD_DROPOUT[arch], image_size=256).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    result = {}

    def latency(n):
        x = torch.randn(n, 3, 256, 256, device=device)
        with torch.no_grad():
            return time_call(lambda: model(x), device, 2, 5)

    try:
        result["inference_ips"] = batch / latency(batch)
        x = torch.randn(batch, 3, 256, 256, device=device, requires_grad=True)

        def gradient():
            loss = model(x).sum()
            torch.autograd.grad(loss, x)

        result["gradient_ips"] = batch / time_call(gradient, device, 2, 4)
    except RuntimeError as exc:
        if not is_oom(exc):
            raise
        result["eval_oom"] = True
        result.setdefault("inference_ips", 1.0)
        result.setdefault("gradient_ips", 1.0)
    for n in (1, 2, 20, query_batch):
        result[f"latency_{n}"] = latency(n)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def measure_file_loading(batch, workers):
    """Images / s the data loader can decode from the test (or valid) PNG/JPEG files; None if there is no data."""
    from src.evaluation.evaluate import ImageDataset

    try:
        records = discover_images(["test"], limit=48)
    except FileNotFoundError:
        records = discover_images(["valid"], limit=48, full_valid=True)
    if not records:
        return None
    # Decode in this process and scale by the number of workers: timing a DataLoader over so few images mostly measured
    # the start-up of the worker processes (several seconds on Windows) and gave a throughput far below the real one.
    dataset = ImageDataset([str(r["path"]) for r in records], 256, "bilinear")
    dataset[0]                                  # imports and caches are warmed up outside the timing
    started = time.perf_counter()
    for i in range(1, len(dataset)):
        dataset[i]
    per_image = (time.perf_counter() - started) / max(len(dataset) - 1, 1)
    return max(1, min(workers, os.cpu_count() or 1)) / per_image


def measure_corruptions(keys):
    """Seconds per image (all levels) of every corruption, on a few real training images (one process)."""
    from src.corruptions.generate_corruptions import generate_corruptions

    seconds = {}
    with tempfile.TemporaryDirectory(prefix="estimate_corruptions_") as tmp:
        for key in keys:
            started = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                generate_corruptions([key], ["train"], limit=3, output_root=Path(tmp))
            seconds[key] = (time.perf_counter() - started) / 6
    return seconds


def measure_architecture(arch, profile, device, quick, warnings):
    """Everything that depends on the architecture."""
    training_cfg = load_yaml(CONFIGS_DIR / "training" / f"{arch}.yaml")
    data_cfg = training_cfg["data"]
    batch = int(profile["train_batch_size"][arch])
    adv_batch = int(profile["adversarial_training_batch_size"][arch])
    workers, eval_batch, query_batch = (int(profile["num_workers"]), int(profile["eval_batch_size"]),
                                        int(profile["query_batch_size"]))
    iterations = 3 if quick else 5

    print(f"[{arch}] measuring training speed ...")
    step_plain = measure_training_step(arch, batch, device, profile, iterations=iterations)
    adv_defaults = (training_cfg.get("defense") or {}).get("adversarial_training") or {}
    step_adv = measure_training_step(arch, adv_batch, device, profile, {**adv_defaults, "enabled": True},
                                     iterations=iterations)
    for label, value, size in (("training", step_plain, batch), ("adversarial training", step_adv, adv_batch)):
        if value is None:
            warnings.append(f"{arch}: {label} at batch size {size} does NOT fit into GPU memory: lower "
                            "train_batch_size / adversarial_training_batch_size in configs/hardware.yaml.")

    print(f"[{arch}] measuring the data loader ...")
    variants = {"plain": {}, "gaussian": {"gaussian_augmentation": {"enabled": True, "sigmas_255": [1, 2, 4, 8],
                                                                     "probability": 0.5}},
                "augmix": {"augmix": {"enabled": True, "severity": 3, "mixture_width": 3, "chain_depth": -1,
                                      "alpha": 1.0, "all_ops": False}}}
    load_seconds, n_train = {}, 0
    for name, extra in variants.items():
        load_seconds[name], n_train = measure_loader({**data_cfg, **extra}, batch, workers, 6 if quick else 10)
    load_seconds["adversarial"] = load_seconds["plain"] * adv_batch / batch

    print(f"[{arch}] measuring inference and gradient throughput ...")
    inference = measure_inference(arch, device, eval_batch, query_batch)
    if inference.get("eval_oom"):
        warnings.append(f"{arch}: evaluation / attacks at batch size {eval_batch} do NOT fit into GPU memory: lower "
                        "eval_batch_size in configs/hardware.yaml.")
    return {"training_cfg": training_cfg, "batch": batch, "adv_batch": adv_batch, "step_plain": step_plain,
            "step_adv": step_adv, "load_seconds": load_seconds, "n_train": n_train, "inference": inference}


# =========================================================
# STEP ESTIMATES
# =========================================================

def run_variant(name):
    """Which training measurement applies to a run name."""
    if name.endswith("_advtrain"):
        return "adversarial"
    if name.endswith("_augmix"):
        return "augmix"
    if name.endswith("_gaussaug"):
        return "gaussian"
    return "plain"


def estimate(cfg, profile, device, models="resnet", quick=False):
    """Measure the machine and return the estimate dict (steps, measurements, warnings)."""
    archs = selected_architectures(cfg, models)
    assumed_epochs = int((cfg.get("estimate") or {}).get("assumed_plateau_epochs", 15))
    warnings = []
    per_arch = {arch: measure_architecture(arch, profile, device, quick, warnings) for arch in archs}
    workers, eval_batch = int(profile["num_workers"]), int(profile["eval_batch_size"])
    query_batch = int(profile["query_batch_size"])

    first = per_arch[archs[0]]
    file_ips = measure_file_loading(eval_batch, workers) or float("inf")

    print("Measuring the corruptions ...")
    corruption_cfg = load_yaml(CONFIGS_DIR / "corruptions.yaml")["corruptions"]
    corruption_seconds = {} if quick else measure_corruptions(list(corruption_cfg))
    parallel_workers = max(1, workers)                 # generate_corruptions runs in `workers` processes

    # ---- dataset sizes ------------------------------------------------------------------
    n_train = first["n_train"]
    n_valid_full = len(discover_images(["valid"], full_valid=True))
    try:
        n_test = len(discover_images(["test"]))
    except FileNotFoundError:
        n_test = n_valid_full // 2
    n_valid = n_valid_full - n_test
    n_all = n_train + n_valid_full

    # ---- grids from the configs -------------------------------------------------------------
    attacks = load_yaml(CONFIGS_DIR / "attacks.yaml")
    gradient_steps, settings = {}, {}
    for name in cfg["white_box_attacks"]:
        spec = attacks[name]
        iteration_list = spec.get("iterations") or [1]
        gradient_steps[name] = len(spec["epsilons_255"]) * sum(iteration_list)
        settings[name] = len(spec["epsilons_255"]) * len(iteration_list)
    n_settings = sum(settings.values())
    n_sources = len(archs)
    corruption_levels = sum(len(v["levels"]) for v in corruption_cfg.values())

    bb = attacks["blackbox"]
    max_q, n_images = int(bb["max_queries"]), int(bb["n_images"])

    # evaluation.extra_args of configs/pipeline.yaml change what every evaluate step does
    eval_extra = [str(a) for a in (cfg.get("evaluation") or {}).get("extra_args") or []]

    def eval_flag(name):
        return int(eval_extra[eval_extra.index(name) + 1]) if name in eval_extra and \
            eval_extra.index(name) + 1 < len(eval_extra) else None

    eval_limit = eval_flag("--limit")
    n_images = eval_flag("--n-images") or n_images
    max_q = eval_flag("--max-queries") or max_q
    skip_blackbox = "--skip-blackbox" in eval_extra
    skip_robustness = "--skip-robustness" in eval_extra
    fd_block, nes_pop = int(bb["fd"]["block_size"]), int(bb["nes"]["population"])
    parallel_blackbox = bool(profile.get("parallel_blackbox")) and device.type == "cuda"

    def blackbox_seconds(inference):
        lat = lambda n: inference[f"latency_{n}"] if f"latency_{n}" in inference else inference["latency_1"] * n
        fd_iter = math.ceil(fd_block / query_batch) * lat(min(query_batch, fd_block)) + lat(1)
        nes_iter = lat(2 * nes_pop) + lat(1)
        parts = [(max_q / (fd_block + 1)) * fd_iter, (max_q / (2 * nes_pop + 1)) * nes_iter,
                 (max_q / 2) * lat(2)]
        per_image = max(parts) * 1.2 if parallel_blackbox else sum(parts)
        return 0.9 * n_images * per_image

    def arch_of(name):
        return next(a for a in archs if name == a or name.startswith(a + "_"))

    def epoch_seconds(arch, variant):
        m = per_arch[arch]
        compute = (m["step_adv"] if variant == "adversarial" else m["step_plain"]) or 0.0
        size = m["adv_batch"] if variant == "adversarial" else m["batch"]
        iteration = max(compute, m["load_seconds"][variant])
        return math.ceil(m["n_train"] / size) * iteration + n_valid / m["inference"]["inference_ips"]

    def train_range(name, hours):
        arch = arch_of(name)
        stop = per_arch[arch]["training_cfg"]["train"].get("early_stopping") or {}
        epoch = epoch_seconds(arch, run_variant(name))
        limit = 3600 * hours
        minimum_epochs = max(int(stop.get("min_epochs") or 0), math.ceil(60 * float(stop.get("min_minutes") or 0) / epoch))
        minimum = min(limit, minimum_epochs * epoch)
        expected = min(limit, max(minimum, assumed_epochs * epoch))
        return minimum, expected, limit + epoch

    # ---- one estimate per pipeline step ---------------------------------------------------------
    steps = build_steps(cfg, PipelineState(STATE_PATH), Namespace(download=False, extend_hours=0.0, models=models))
    dataset_gb = (sum(p.stat().st_size for p in DATASET_ROOT.rglob("*") if p.is_file()) / 2 ** 30
                  if DATASET_ROOT.exists() else 1)
    hours = cfg["time_limit_hours"]
    result = {}
    for step in steps:
        sid = step.id
        low = high = None
        if sid in ("setup/raw_manifest", "verify/raw_manifest"):
            expected = dataset_gb * 8 + 5
        elif sid.startswith("setup/"):
            expected = 30
        elif sid.startswith("verify/smoke_training"):
            expected = 180
        elif sid == "verify/unit_tests":
            expected = 60
        elif sid.startswith("verify/"):
            expected = 600
        elif sid.startswith("data/poison"):
            n_rates = sum(token.replace(".", "", 1).isdigit() for token in sid.split("_"))
            expected = (0.03 * n_train * max(n_rates, 1) + (0.03 * n_valid_full if "backdoor" in sid else 0) + 20)
        elif sid.startswith("data/corruption_"):
            key = sid[len("data/corruption_"):]
            expected = corruption_seconds.get(key, 0.15) * n_all / parallel_workers
        elif sid.startswith("train/"):
            name = sid.split("/", 1)[1]
            limit_hours = hours["baseline"] if name in archs else hours["default"]
            low, expected, high = train_range(name, limit_hours)
        elif sid.startswith("sanitize/"):
            expected = n_train / min(per_arch[arch_of(sid.split("/", 1)[1])]["inference"]["inference_ips"], file_ips) + 180
        elif sid.startswith("attack/"):
            _, arch, attack = sid.split("/")
            inference = per_arch[arch]["inference"]
            expected = (n_test * gradient_steps[attack] / inference["gradient_ips"]
                        + 3 * n_test * settings[attack] / inference["inference_ips"] + 0.02 * n_test * settings[attack])
        elif sid.startswith("evaluate/"):
            inference = per_arch[arch_of(sid.split("/", 1)[1])]["inference"]
            n_eval = min(n_test, 2 * eval_limit) if eval_limit else n_test         # --limit N = N images per class
            groups = 0 if skip_robustness else corruption_levels + n_settings * n_sources
            passes = n_eval * (1 + groups)                    # clean images once + every generated group
            expected = (passes / min(inference["inference_ips"], file_ips)
                        + (0 if skip_blackbox else blackbox_seconds(inference)) + 60)
        elif sid == "report":
            expected = 300
        else:
            expected = 60
        result[sid] = {"low": round(low if low is not None else 0.7 * expected),
                       "expected": round(expected),
                       "high": round(high if high is not None else 1.5 * expected)}

    return {
        "created": datetime.now().isoformat(timespec="seconds"), "profile": profile["name"], "models": models,
        "steps": result, "warnings": warnings,
        "measured": {
            arch: {"train_step_s": m["step_plain"], "adversarial_step_s": m["step_adv"],
                   "loader_s_per_batch": m["load_seconds"], "batch": m["batch"], "adversarial_batch": m["adv_batch"],
                   "epoch_s": {v: round(epoch_seconds(arch, v), 1) for v in ("plain", "gaussian", "augmix", "adversarial")},
                   "inference_ips": round(m["inference"]["inference_ips"], 1),
                   "gradient_ips": round(m["inference"]["gradient_ips"], 1),
                   "blackbox_seconds_per_model": round(blackbox_seconds(m["inference"]))}
            for arch, m in per_arch.items()} | {"shared": {
                "n_train": n_train, "n_valid": n_valid, "n_test": n_test, "file_loading_ips": round(file_ips, 1),
                "corruption_seconds_per_image": corruption_seconds}},
    }


def summarize(plan, steps_done):
    """Print the plan grouped by phase; returns (low, expected, high) seconds of the steps that are not done yet."""
    groups = {}
    for sid, e in plan["steps"].items():
        if sid.startswith("data/corruption_"):
            group = "corruptions"
        elif sid.startswith("train/"):
            group = "training"
        else:
            group = sid.split("/")[0]
        entry = groups.setdefault(group, [0, 0, 0, 0])
        if sid in steps_done:
            continue
        entry[0] += e["low"]
        entry[1] += e["expected"]
        entry[2] += e["high"]
        entry[3] += 1
    print(f"\n{'phase':<14}{'steps':>6}{'low':>11}{'expected':>11}{'high':>11}")
    total = [0, 0, 0]
    for group, (low, expected, high, count) in groups.items():
        print(f"{group:<14}{count:>6}{format_hours(low):>11}{format_hours(expected):>11}{format_hours(high):>11}")
        total = [total[0] + low, total[1] + expected, total[2] + high]
    print(f"{'TOTAL':<14}{'':>6}{format_hours(total[0]):>11}{format_hours(total[1]):>11}{format_hours(total[2]):>11}")
    return tuple(total)


def run_estimate(cfg, profile_name=None, budget_hours=None, quick=False, write=True, models="resnet"):
    """Measure, print and save the estimate. Returns 0, or 3 if the expected time exceeds the budget."""
    if profile_name:
        set_profile(profile_name)
    profile, device = get_profile(), select_device()
    print(f"Estimating on {describe(device)} for --models {models}")
    plan = estimate(cfg, profile, device, models, quick)

    state = PipelineState(STATE_PATH)
    done = {sid for sid, record in state.data.items() if record.get("status") == "done"}
    done |= {sid for sid in plan["steps"] if sid.startswith("train/")
             and read_training_state(MODELS_DIR / sid.split("/", 1)[1]).get("status") == "completed"}
    low, expected, high = summarize(plan, done)

    for arch, m in plan["measured"].items():
        if arch == "shared":
            continue
        print(f"\n[{arch}] epoch time: plain {m['epoch_s']['plain']:.0f} s | Gaussian {m['epoch_s']['gaussian']:.0f} s | "
              f"AugMix {m['epoch_s']['augmix']:.0f} s | adversarial {m['epoch_s']['adversarial']:.0f} s "
              f"(batch {m['batch']}); black-box per model about {m['blackbox_seconds_per_model'] / 60:.0f} min")
    now = datetime.now()
    print(f"Expected finish if started now: {(now + timedelta(seconds=expected)).strftime('%a %H:%M')} "
          f"(earliest {(now + timedelta(seconds=low)).strftime('%a %H:%M')}, "
          f"latest {(now + timedelta(seconds=high)).strftime('%a %H:%M')})")
    for warning in plan["warnings"]:
        print(f"[WARNING] {warning}")
    code = 0
    if budget_hours:
        budget = 3600 * budget_hours
        verdict = ("fits" if high <= budget else "may NOT fit (worst case over budget)") if expected <= budget else \
            "does NOT fit"
        print(f"Budget {budget_hours:g} h: the plan {verdict} (expected {expected / 3600:.1f} h, worst case {high / 3600:.1f} h). "
              "Shorten it with time_limit_hours / fewer rates in configs/pipeline.yaml, or run fewer models.")
        code = 0 if expected <= budget else 3
    if write:
        ESTIMATE_JSON.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if ESTIMATE_JSON.exists():
            try:
                existing = json.loads(ESTIMATE_JSON.read_text(encoding="utf-8")).get("steps", {})
            except json.JSONDecodeError:
                existing = {}
        plan["steps"] = {**existing, **plan["steps"]}          # keep estimates of other --models groups
        ESTIMATE_JSON.write_text(json.dumps(plan, indent=1), encoding="utf-8")
        print(f"Estimate saved to {ESTIMATE_JSON}")
    return code


def main():
    parser = argparse.ArgumentParser(description="Estimate how long the overnight pipeline takes on this machine.")
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pipeline.yaml"))
    parser.add_argument("--profile", default=None)
    parser.add_argument("--models", choices=list(MODEL_GROUPS), default="resnet")
    parser.add_argument("--budget-hours", type=float, default=None)
    parser.add_argument("--quick", action="store_true", help="Fewer measurements (rougher numbers, faster).")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    return run_estimate(load_yaml(args.config), args.profile, args.budget_hours, args.quick, not args.no_write,
                        args.models)


if __name__ == "__main__":
    sys.exit(main())
