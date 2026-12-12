"""
Run the black-box attacks (finite differences, NES, boundary attack) against one trained model.

The attacks themselves are in src/attacks/blackbox.py; this module gives them an oracle for the model, picks the
test images, records the cost and the outcome of every attack and caches everything:

  * oracle access: fd and nes get class probabilities (score-based), boundary gets predicted labels only
    (decision-based);
  * images: n_images test images (half fake, half real, fixed seed). Only images the model classifies
    correctly are attacked; the others are listed with attacked = False;
  * for every attacked image: queries used, queries until success, success, L-infinity and L2 size of the
    perturbation (on the saved 8-bit PNG) and wall-clock time;
  * the adversarial PNGs and one results.csv per setting go to Data/Blackbox_dat/<attack>/<model_tag>/eps_<e>_255_q_<q>/.
    Each row stores a signature of everything that influences it (attack settings, budget, checkpoint, image),
    so a rerun only attacks images whose row is missing or out of date.

A summary per attack (the numbers the report uses) is written to results/evaluation/<model_tag>/blackbox.csv.

Run:
    python -m src.attacks.run_blackbox --model resnet50
    python -m src.attacks.run_blackbox --model resnet50 --attacks fd nes --max-queries 500 --n-images 50
    python -m src.attacks.run_blackbox --model resnet50 --smoke
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from src.attacks.attack_methods import get_logits
from src.attacks.blackbox import (
    LabelOracle,
    ScoreOracle,
    boundary_attack,
    finite_difference_attack,
    nes_attack,
)
from src.data.transforms import NORM_PRESETS
from src.models.factory import load_model
from src.utils.config import add_model_arguments, load_yaml, resolve_model_config
from src.utils.hardware import get_profile, select_device, synchronize
from src.utils.io import CLASS_NAMES, discover_images, fmt_255, load_clean_uint8, save_png_atomic
from src.utils.paths import BLACKBOX_DATA_DIR, CONFIGS_DIR, RESULTS_DIR
from src.utils.seed import set_reproducibility, stable_id, stable_seed

ATTACKS = {
    "fd": {"name": "FD", "folder": "Finite_Differences", "oracle": "score"},
    "nes": {"name": "NES", "folder": "NES", "oracle": "score"},
    "boundary": {"name": "Boundary", "folder": "Boundary_Attack", "oracle": "label"},
}
CODE_VERSION = 1       # bump when an attack's behaviour changes: invalidates cached results

RESULT_FIELDS = [
    "image_id", "source_relative_path", "split", "class_name", "label", "attack", "oracle", "epsilon_255",
    "max_queries", "model_tag", "model_checkpoint_sha256", "seed", "clean_pred", "attacked", "adv_pred",
    "success", "success_within_eps", "queries", "queries_to_success", "iterations", "linf_255", "l2",
    "time_seconds", "output_relative_path", "signature",
]

BLACKBOX_FIELDS = [
    "eval_model_tag", "eval_checkpoint_sha256", "attack", "oracle", "epsilon_255", "max_queries", "split", "n",
    "n_attacked", "clean_accuracy", "adversarial_accuracy", "attack_success_rate",
    "attack_success_rate_within_eps", "mean_queries", "median_queries", "mean_queries_successful",
    "mean_linf_255", "mean_l2", "mean_time_seconds",
]


# =========================================================
# HELPERS
# =========================================================

def select_images(records, n_images, seed):
    """n_images records, half per class, drawn with a fixed seed (a smaller n is a prefix of a larger one)."""
    chosen = []
    for i, class_name in enumerate(CLASS_NAMES):
        members = [r for r in records if r["class_name"] == class_name]
        k = n_images // 2 + (1 if i < n_images % 2 else 0)
        order = np.random.default_rng([seed, i]).permutation(len(members))
        chosen += [members[j] for j in order[:k]]
    return chosen


def read_results(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["source_relative_path"]: row for row in csv.DictReader(f)}


def write_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    os.replace(tmp, path)


def is_true(value):
    return str(value) == "True"


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_or_blank(values):
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.6f}" if values else ""


def summarize(rows, model_tag, ckpt_sha, attack_key, split, epsilon_255, max_queries):
    """One summary row (BLACKBOX_FIELDS) from the per-image rows of one attack."""
    n = len(rows)
    attacked = [r for r in rows if is_true(r["attacked"])]
    successful = [r for r in attacked if is_true(r["success"])]
    queries = [float(r["queries"]) for r in attacked]
    return {
        "eval_model_tag": model_tag, "eval_checkpoint_sha256": ckpt_sha,
        "attack": ATTACKS[attack_key]["name"], "oracle": ATTACKS[attack_key]["oracle"],
        "epsilon_255": epsilon_255, "max_queries": max_queries, "split": split,
        "n": n, "n_attacked": len(attacked),
        "clean_accuracy": f"{sum(str(r['clean_pred']) == str(r['label']) for r in rows) / n:.6f}" if n else "",
        "adversarial_accuracy": f"{sum(str(r['adv_pred']) == str(r['label']) for r in rows) / n:.6f}" if n else "",
        "attack_success_rate": f"{len(successful) / len(attacked):.6f}" if attacked else "",
        "attack_success_rate_within_eps":
            f"{sum(is_true(r['success_within_eps']) for r in attacked) / len(attacked):.6f}" if attacked else "",
        "mean_queries": f"{statistics.fmean(queries):.2f}" if queries else "",
        "median_queries": f"{statistics.median(queries):.1f}" if queries else "",
        "mean_queries_successful":
            mean_or_blank([to_float(r["queries_to_success"]) for r in successful]),
        "mean_linf_255": mean_or_blank([to_float(r["linf_255"]) for r in successful]),
        "mean_l2": mean_or_blank([to_float(r["l2"]) for r in successful]),
        "mean_time_seconds": mean_or_blank([to_float(r["time_seconds"]) for r in attacked]),
    }


def write_summary(path, summaries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BLACKBOX_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)


# =========================================================
# MAIN ENTRY (also used by src.evaluation.evaluate)
# =========================================================

def run_blackbox_attacks(model, args, ckpt_sha, device, attack_keys, split="test", n_images=None,
                         max_queries=None, epsilon_255=None, query_batch_size=None, overwrite=False, timing=None):
    """
    Attack `model` (already loaded, eval mode, returning [B, >=2] logits) with the given attacks.
    Unset budgets come from the `blackbox` section of configs/attacks.yaml (the query batch size from the hardware
    profile). timing: optional src.utils.timing.TimingLog that receives the duration of every attack.
    Returns one summary dict per attack.
    """
    cfg = load_yaml(CONFIGS_DIR / "attacks.yaml")["blackbox"]
    n_images = int(n_images if n_images is not None else cfg["n_images"])
    max_queries = int(max_queries if max_queries is not None else cfg["max_queries"])
    epsilon_255 = float(epsilon_255 if epsilon_255 is not None else cfg["epsilon_255"])
    query_batch_size = int(query_batch_size if query_batch_size is not None else get_profile()["query_batch_size"])
    seed = int(cfg.get("seed", args.seed))
    if epsilon_255 < 1 or epsilon_255 != int(epsilon_255):
        raise ValueError("epsilon must be a whole number >= 1 (in 1/255 units): the images are saved as 8-bit PNG.")
    epsilon_255 = int(epsilon_255)
    epsilon = epsilon_255 / 255.0

    mean, std = NORM_PRESETS[args.norm]
    model_tag = args.model_tag or args.model
    class_order = tuple(args.class_order)
    size, interpolation = args.image_size, args.interpolation
    setting = f"eps_{fmt_255(epsilon_255)}_255_q_{max_queries}"

    def probability_fn(x):
        return torch.softmax(get_logits(model, x, mean, std).float(), dim=1)

    records = discover_images([split], class_order=class_order)
    if not records:
        raise RuntimeError(f"No {split} images found.")
    sample = select_images(records, n_images, seed)

    def load_tensor(path):
        array = load_clean_uint8(path, size, interpolation)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous().to(device)

    pools = {}

    def init_pool(label):
        """Images of the other class used as starting points of the boundary attack."""
        if label not in pools:
            wanted = (int(cfg["boundary"]["init_tries"]) + 1) // 2
            others = [r for r in records if r["label"] != label]
            order = np.random.default_rng([seed, 1000 + label]).permutation(len(others))
            pools[label] = [load_tensor(others[j]["path"]).float() / 255.0 for j in order[:wanted]]
        return pools[label]

    print("=" * 70)
    print("BLACK-BOX ATTACKS")
    print("=" * 70)
    print(f"Model: {model_tag} | checkpoint sha256 {ckpt_sha[:12]}... | device: {device}")
    print(f"Images: {len(sample)} {split} images (of {len(records):,}) | budget {max_queries} queries/image | "
          f"epsilon {epsilon_255}/255 | query batch {query_batch_size}")

    # The attacks send tiny batches and wait for the GPU between queries, so on CUDA the three attacks are run in
    # parallel threads (profile key parallel_blackbox): the GPU serves one attack while another runs its Python code.
    parallel = bool(get_profile().get("parallel_blackbox")) and len(attack_keys) > 1 and device.type == "cuda"
    if parallel:
        print("Running the attacks in parallel threads (the per-attack times in the log include the contention).")

    def run_one(key):
        spec = ATTACKS[key]
        params = dict(cfg[key])
        out_root = BLACKBOX_DATA_DIR / spec["folder"] / model_tag / setting
        results_path = out_root / "results.csv"
        rows = {} if overwrite else read_results(results_path)
        done = skipped = 0
        attack_started = time.perf_counter()
        print(f"\n{spec['name']} ({spec['oracle']}-based) -> {out_root}")

        try:
            for index, record in enumerate(sample, 1):
                rel_source = record["relative_path"].as_posix()
                rel_output = record["relative_path"].with_suffix(".png").as_posix()
                signature = hashlib.sha256(json.dumps({
                    "version": CODE_VERSION, "attack": key, "params": params, "epsilon_255": epsilon_255,
                    "max_queries": max_queries, "checkpoint_sha256": ckpt_sha, "seed": seed, "image_size": size,
                    "interpolation": interpolation, "norm": args.norm, "class_order": class_order,
                    "image": rel_source,
                }, sort_keys=True).encode("utf-8")).hexdigest()[:16]

                old = rows.get(rel_source)
                if (old is not None and old["signature"] == signature
                        and (not is_true(old["attacked"]) or (out_root / old["output_relative_path"]).exists())):
                    skipped += 1
                    continue

                label = record["label"]
                clean = load_tensor(record["path"])
                clean01 = clean.float() / 255.0
                with torch.no_grad():
                    clean_pred = int(probability_fn(clean01.unsqueeze(0)).argmax(dim=1).item())

                row = {
                    "image_id": stable_id(key, model_tag, rel_source), "source_relative_path": rel_source,
                    "split": split, "class_name": record["class_name"], "label": label, "attack": spec["name"],
                    "oracle": spec["oracle"], "epsilon_255": epsilon_255, "max_queries": max_queries,
                    "model_tag": model_tag, "model_checkpoint_sha256": ckpt_sha, "seed": seed,
                    "clean_pred": clean_pred, "attacked": clean_pred == label, "adv_pred": clean_pred,
                    "success": "", "success_within_eps": "", "queries": 0, "queries_to_success": "",
                    "iterations": 0, "linf_255": "", "l2": "", "time_seconds": "",
                    "output_relative_path": "", "signature": signature,
                }

                if clean_pred == label:
                    image_seed = stable_seed(seed, key, rel_source)
                    if spec["oracle"] == "score":
                        oracle = ScoreOracle(probability_fn, max_queries, query_batch_size)
                    else:
                        oracle = LabelOracle(probability_fn, max_queries, query_batch_size)

                    synchronize(device)
                    started = time.perf_counter()
                    if key == "fd":
                        result = finite_difference_attack(
                            oracle, clean01, label, epsilon, image_seed,
                            attack_resolution=int(params["attack_resolution"]), block_size=int(params["block_size"]),
                            probe=float(params["probe_255"]) / 255.0, step_fraction=float(params["step_fraction"]))
                    elif key == "nes":
                        result = nes_attack(
                            oracle, clean01, label, epsilon, image_seed,
                            population=int(params["population"]), sigma=float(params["sigma"]),
                            step=float(params["step_255"]) / 255.0,
                            noise_resolution=int(params["noise_resolution"]), momentum=float(params["momentum"]))
                    else:
                        result = boundary_attack(
                            oracle, clean01, label, init_pool(label), image_seed,
                            spherical_step=float(params["spherical_step"]), source_step=float(params["source_step"]),
                            step_adaptation=float(params["step_adaptation"]),
                            adapt_window=int(params["adapt_window"]), init_tries=int(params["init_tries"]),
                            binary_search_steps=int(params["binary_search_steps"]))
                    synchronize(device)
                    elapsed = time.perf_counter() - started

                    # The result is judged on the 8-bit image that is saved, with the model itself (not an attack query).
                    adv_u8 = torch.round(result["adv"].clamp(0, 1) * 255).to(torch.uint8)
                    with torch.no_grad():
                        adv_pred = int(probability_fn(adv_u8.float().unsqueeze(0) / 255.0).argmax(dim=1).item())
                    diff = (adv_u8.int() - clean.int()).float()
                    linf, l2 = float(diff.abs().max()), float(diff.norm()) / 255.0

                    out_path = out_root / rel_output
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    save_png_atomic(adv_u8.permute(1, 2, 0).cpu().numpy(), out_path)

                    success = adv_pred != label
                    row.update({
                        "adv_pred": adv_pred, "success": success,
                        "success_within_eps": success and linf <= epsilon_255 + 1e-6,
                        "queries": result["queries"],
                        "queries_to_success": result["queries"] if success else "",
                        "iterations": result["iterations"], "linf_255": f"{linf:.4f}", "l2": f"{l2:.6f}",
                        "time_seconds": f"{elapsed:.3f}", "output_relative_path": rel_output,
                    })

                rows[rel_source] = row
                done += 1
                if index % 10 == 0 or index == len(sample):
                    if not parallel:
                        print(f"\r  {index}/{len(sample)} images", end="", flush=True)
                if done % 10 == 0:
                    write_results(results_path, rows)
        finally:
            write_results(results_path, rows)

        mine = [rows[r["relative_path"].as_posix()] for r in sample if r["relative_path"].as_posix() in rows]
        summary = summarize(mine, model_tag, ckpt_sha, key, split, epsilon_255, max_queries)
        if timing is not None:
            timing.record("blackbox", spec["name"], time.perf_counter() - attack_started,
                          f"attacked_now={done} cached={skipped} queries={max_queries} parallel={parallel}")
        print(f"\n  {spec['name']}: attacked now: {done} | cached: {skipped} | clean acc {summary['clean_accuracy']} | "
              f"adversarial acc {summary['adversarial_accuracy']} | success rate {summary['attack_success_rate']} | "
              f"mean queries {summary['mean_queries']} | mean time {summary['mean_time_seconds']} s")
        return summary

    if parallel:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(attack_keys)) as executor:
            summaries = list(executor.map(run_one, attack_keys))
    else:
        summaries = [run_one(key) for key in attack_keys]

    return summaries


def main():
    parser = argparse.ArgumentParser(description="Run black-box attacks against one trained model.")
    add_model_arguments(parser)
    parser.add_argument("--attacks", nargs="+", choices=[*ATTACKS, "all"], default=["all"])
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--n-images", type=int, default=None, help="Default: configs/attacks.yaml (blackbox).")
    parser.add_argument("--max-queries", type=int, default=None, help="Query budget per image.")
    parser.add_argument("--epsilon", type=int, default=None, help="L-infinity budget in 1/255 units (whole number).")
    parser.add_argument("--query-batch-size", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Ignore cached results and attack every image again.")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny run to check that everything works: 4 images, 100 queries (unless set explicitly).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where blackbox.csv is written. Default: results/evaluation/<model_tag> "
                             "(results/smoke/<model_tag> with --smoke, so a smoke run never replaces real results).")
    args = parser.parse_args()

    if args.smoke:
        args.n_images = args.n_images if args.n_images is not None else 4
        args.max_queries = args.max_queries if args.max_queries is not None else 100

    resolve_model_config(args)
    set_reproducibility(args.seed)
    device = select_device()
    model, sha = load_model(args, device)

    keys = list(ATTACKS) if "all" in args.attacks else list(dict.fromkeys(args.attacks))
    summaries = run_blackbox_attacks(
        model, args, sha, device, keys, split=args.split, n_images=args.n_images, max_queries=args.max_queries,
        epsilon_255=args.epsilon, query_batch_size=args.query_batch_size, overwrite=args.overwrite,
    )
    out_dir = args.output_dir or RESULTS_DIR / ("smoke" if args.smoke else "evaluation") / (args.model_tag or args.model)
    write_summary(out_dir / "blackbox.csv", summaries)
    print(f"\nSummary written to {out_dir / 'blackbox.csv'}")


if __name__ == "__main__":
    main()
