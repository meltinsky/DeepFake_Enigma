"""
Overnight pipeline: data, training, verification, attacks, evaluation and report in one command.

    python -m src.pipeline.run_all                 # run everything that is not finished yet (ResNet50 only)
    python -m src.pipeline.run_all --models vit    # only the ViT-B/16 models (second run)
    python -m src.pipeline.run_all --models all    # both; finished steps are skipped, ResNet evaluations are repeated to add
                                                   # the ResNet <-> ViT transfer results
    python -m src.pipeline.run_all --list          # show every step and its state, run nothing
    python -m src.pipeline.run_all --only "^train/" # only the steps whose id matches the regular expression
    python -m src.pipeline.run_all --extend-hours 1 # give models that stopped on the time limit one more hour
    python -m src.pipeline.run_all --budget-hours 10 # measure this machine first and warn if the plan does not fit in 10 h
    python -m src.pipeline.run_all --estimate      # only measure and print the time estimate
    python -m src.pipeline.status [--watch|--serve] # live status from another terminal / browser (status.html)

What it runs, in order (ids in brackets; parameters in configs/pipeline.yaml):
    setup       raw-data manifest, valid/test split                                   [setup/...]
    verify      smoke test of the training pipeline, unit tests                       [verify/...]
    data        poisoned training sets, then every corruption for train, valid, test  [data/...]
    train       baseline, label flipping, backdoor, adversarial training, Gaussian
                augmentation, AugMix                                                  [train/<run>]
    sanitize    detect the poisoned images of the backdoor / label-flipping models and
                train the sanitized models                                            [sanitize/..., train/<run>]
    attack      FGSM, PGD, BIM, MI-FGSM against each baseline (test split)            [attack/<arch>/<attack>]
    evaluate    every model: clean, corruptions, white-box, transfer, black-box,
                backdoor, size and speed                                              [evaluate/<run>]
    report      tables, plots and report.md                                           [report]

Robustness
  * Every step is a separate process. If it fails it is tried again (3 attempts, configs/pipeline.yaml); a training step
    resumes from its last saved epoch on every attempt. After the last failed attempt the pipeline stops (exit code 1)
    -- except verification steps, which are only reported.
  * Run the same command again after a crash, a reboot or Ctrl+C: finished steps are skipped, an unfinished training
    continues from its last checkpoint (results/pipeline/state.json, Models/<run>/training_state.json), an unfinished
    evaluation or dataset generation continues from its cache.
  * A model stops training when its validation metrics plateau (lenient rule in configs/training/*.yaml) or after its
    time limit (1 h, baseline 2 h); both end cleanly at the last checkpoint. Models that ended on the time limit can
    be continued later with --extend-hours.

Logs (results/pipeline/): pipeline.log (events), timings.csv (seconds per step and attempt), logs/<step>.log (all
output of each step), summary.csv (state of every step), status.html / status.json (live status, refreshed every 15 s:
current step, training progress, time left). Optional phone/chat notifications: configs/pipeline.yaml (`notifications:`). Per model: results/training/<run>/experiment_*/history.csv
(loss, accuracy, seconds per epoch), results/evaluation/<tag>/timings.csv (seconds per corruption / attack / component).
"""

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from src.pipeline.notify import send as send_notification
from src.pipeline.status import LOG_DIR, PIPELINE_DIR, StatusWriter, format_seconds
from src.training.experiment import read_training_state
from src.utils.config import load_yaml
from src.utils.metadata import adversarial_source_list
from src.utils.paths import (
    CONFIGS_DIR, DATASET_ROOT, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, SPLIT_MANIFEST,
)
from src.utils.timing import TimingLog

STATE_PATH = PIPELINE_DIR / "state.json"
RAW_MANIFEST = RESULTS_DIR / "raw_manifest.json"
PROGRESS = re.compile(r"\d+%\|")           # tqdm bars: shown on the console, not written to the log files


# =========================================================
# STATE AND LOGGING
# =========================================================

class PipelineState:
    """results/pipeline/state.json: status, attempts, seconds and finish time of every step."""

    def __init__(self, path):
        self.path = path
        self.data = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.data = {}

    def get(self, step_id):
        return self.data.get(step_id, {})

    def update(self, step_id, **fields):
        self.data[step_id] = {**self.data.get(step_id, {}), **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


def log_event(text):
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')} {text}"
    print(line, flush=True)
    with open(PIPELINE_DIR / "pipeline.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# =========================================================
# STEPS
# =========================================================

@dataclass
class Step:
    id: str
    kind: str
    command: Callable[[], list]              # argv after the python executable (evaluated before every attempt)
    is_done: Callable[[], bool]
    fatal: bool = True                       # a step that keeps failing stops the pipeline
    attempts: Optional[int] = None           # default: `retries` of the config (verification steps: 1)


def rate_text(rate):
    return f"{float(rate):g}"


def rate_dir(rate):
    return f"rate_{rate_text(rate).replace('.', 'p')}"


MODEL_GROUPS = {"resnet": ["resnet50"], "vit": ["vit_b_16"], "all": ["resnet50", "vit_b_16"]}
CONFIGURATION_ORDER = ["baseline", "labelflip", "backdoor", "advtrain", "gaussaug", "augmix",
                       "sanitized_backdoor", "sanitized_labelflip"]
REQUIRES = {"sanitized_backdoor": "backdoor", "sanitized_labelflip": "labelflip"}


def selected_architectures(cfg, models):
    """Architectures of the --models group, in the order of the config."""
    return [a for a in cfg["architectures"] if a in MODEL_GROUPS[models]]


def data_workers():
    """Processes for the CPU-bound data generation: the hardware profile's worker count."""
    from src.utils.hardware import get_profile
    return int(get_profile()["num_workers"])


def build_steps(cfg, state, args):
    steps = []
    archs = selected_architectures(cfg, getattr(args, "models", "resnet"))
    poisoning = cfg["poisoning"]
    lf_rates, bd_rates = list(poisoning["label_flipping_rates"]), list(poisoning["backdoor_rates"])
    hours = cfg["time_limit_hours"]
    verification = cfg.get("verification") or {}
    eval_extra = [str(a) for a in (cfg.get("evaluation") or {}).get("extra_args") or []]

    configurations = {}
    for arch in archs:
        wanted = list(cfg["architectures"][arch].get("configurations") or ["baseline"])
        unknown = [c for c in wanted if c not in CONFIGURATION_ORDER]
        if unknown:
            raise ValueError(f"Unknown configuration(s) {unknown} for {arch} in configs/pipeline.yaml. "
                             f"Available: {CONFIGURATION_ORDER}")
        for config, needed in REQUIRES.items():
            if config in wanted and needed not in wanted:
                raise ValueError(f"{arch}: '{config}' needs '{needed}' in its configurations (it sanitizes that model).")
        configurations[arch] = [c for c in CONFIGURATION_ORDER if c in wanted]
    all_configs = {c for names in configurations.values() for c in names}

    def done_in_state(step_id):
        return lambda: state.get(step_id).get("status") == "done"

    def add(step_id, kind, command, done=None, **kwargs):
        steps.append(Step(step_id, kind, command, done or done_in_state(step_id), **kwargs))

    # ---- setup ------------------------------------------------------------------
    if args.download:
        add("setup/download", "setup", lambda: ["-m", "scripts.download_dataset"])
    add("setup/raw_manifest", "setup", lambda: ["-m", "src.evaluation.verify_datasets", "--raw-manifest", "write"],
        done=lambda: RAW_MANIFEST.exists())
    add("setup/split", "setup", lambda: ["-m", "src.data.splits"], done=lambda: SPLIT_MANIFEST.exists())

    # ---- verification before anything expensive ------------------------------------
    if verification.get("smoke_training", True):
        for arch in archs:
            add(f"verify/smoke_training_{arch}", "verify",
                lambda arch=arch: ["-m", "src.evaluation.verify_training", "--model", arch, "--limit", "4"],
                fatal=False, attempts=1)
    if verification.get("unit_tests", True):
        add("verify/unit_tests", "verify", lambda: ["-m", "tests.test_attack_methods"], fatal=False, attempts=1)

    # ---- data ------------------------------------------------------------------------
    if all_configs & {"labelflip", "sanitized_labelflip"}:
        add(f"data/poison_label_flipping_{'_'.join(rate_text(r) for r in lf_rates)}", "data",
            lambda: ["-m", "src.poisoning.generate_poisoned", "--method", "label_flipping",
                     "--rates", *[rate_text(r) for r in lf_rates]])
    if all_configs & {"backdoor", "sanitized_backdoor"}:
        add(f"data/poison_backdoor_{'_'.join(rate_text(r) for r in bd_rates)}", "data",
            lambda: ["-m", "src.poisoning.generate_poisoned", "--method", "backdoor",
                     "--rates", *[rate_text(r) for r in bd_rates]])
    if verification.get("datasets", True) and all_configs & {"labelflip", "backdoor"}:
        add("verify/poisoning", "verify", lambda: ["-m", "src.evaluation.verify_poisoning", "--expect-full"],
            fatal=False, attempts=1)
    corruption_keys = list((load_yaml(CONFIGS_DIR / "corruptions.yaml").get("corruptions") or {}))
    for key in corruption_keys:
        add(f"data/corruption_{key}", "data",
            lambda key=key: ["-m", "src.corruptions.generate_corruptions", "--corruption", key,
                             "--splits", *cfg["corruption_splits"], "--workers", str(data_workers())])
    if verification.get("datasets", True):
        add("verify/corruptions", "verify",
            lambda: ["-m", "src.evaluation.verify_datasets", "--expect-full", "--check-reproducible", "3",
                     "--sample", "200"], fatal=False, attempts=1)

    # ---- training --------------------------------------------------------------------
    trigger_args = ["--horizontal-flip", "0", "--color-jitter", "0"]      # a flip/jitter would move/alter the trigger
    runs = []        # dicts: arch, name, extra, hours, sanitize (None or (step id, command builder))
    for arch in archs:
        for config in configurations[arch]:
            if config == "baseline":
                runs.append({"arch": arch, "name": arch, "extra": [], "hours": hours["baseline"], "sanitize": None})
            elif config == "labelflip":
                for r in lf_rates:
                    runs.append({"arch": arch, "name": f"{arch}_labelflip_{rate_text(r)}", "hours": hours["default"],
                                 "extra": ["--train-root", f"Data/Poisoned_dat/Label_Flipping/{rate_dir(r)}"],
                                 "sanitize": None})
            elif config == "backdoor":
                for r in bd_rates:
                    runs.append({"arch": arch, "name": f"{arch}_backdoor_{rate_text(r)}", "hours": hours["default"],
                                 "extra": ["--train-root", f"Data/Poisoned_dat/Backdoor/{rate_dir(r)}", *trigger_args],
                                 "sanitize": None})
            elif config in ("advtrain", "gaussaug", "augmix"):
                flag = {"advtrain": "--adversarial-training", "gaussaug": "--gaussian-augmentation",
                        "augmix": "--augmix"}[config]
                runs.append({"arch": arch, "name": f"{arch}_{config}", "extra": [flag], "hours": hours["default"],
                             "sanitize": None})
            elif config == "sanitized_backdoor":
                for r in bd_rates:
                    poisoned = f"{arch}_backdoor_{rate_text(r)}"
                    runs.append({
                        "arch": arch, "name": f"{arch}_sanitized_backdoor_{rate_text(r)}", "hours": hours["default"],
                        "extra": ["--train-root", f"Data/Poisoned_dat/Backdoor/{rate_dir(r)}", "--exclude-list",
                                  f"Data/Sanitized_dat/Backdoor/{rate_dir(r)}/suspects.csv", *trigger_args],
                        "sanitize": (f"sanitize/{poisoned}", lambda arch=arch, r=r, poisoned=poisoned: [
                            "-m", "src.defenses.sanitize", "--method", "backdoor", "--rate", rate_text(r),
                            "--model", arch, "--checkpoint", f"Models/{poisoned}/best.pth", "--model-tag", poisoned,
                            "--overwrite"])})
            elif config == "sanitized_labelflip":
                for r in lf_rates:
                    poisoned = f"{arch}_labelflip_{rate_text(r)}"
                    runs.append({
                        "arch": arch, "name": f"{arch}_sanitized_labelflip_{rate_text(r)}", "hours": hours["default"],
                        "extra": ["--train-root", f"Data/Poisoned_dat/Label_Flipping/{rate_dir(r)}", "--exclude-list",
                                  f"Data/Sanitized_dat/Label_Flipping/{rate_dir(r)}/suspects.csv"],
                        "sanitize": (f"sanitize/{poisoned}", lambda arch=arch, r=r: [
                            "-m", "src.defenses.sanitize", "--method", "label_flipping", "--rate", rate_text(r),
                            "--model", arch, "--overwrite"])})

    def training_state(name):
        return read_training_state(MODELS_DIR / name)

    def training_done(name):
        def check():
            current = training_state(name)
            if current.get("status") != "completed" or not (MODELS_DIR / name / "best.pth").exists():
                return False
            return not (args.extend_hours and current.get("stop_reason") == "time_limit")
        return check

    def training_command(name, extra, limit_hours, architecture):
        def build():
            model_dir = MODELS_DIR / name
            current = training_state(name)
            command = ["-m", "src.training.train", "--model", architecture, "--run-name", name, *extra]
            if (model_dir / "last.pth").exists():
                command.append("--resume")                    # crash, Ctrl+C or time limit: continue where it stopped
                if args.extend_hours and current.get("stop_reason") == "time_limit":
                    limit_hours_now = current.get("elapsed_seconds", 0) / 3600 + args.extend_hours
                else:
                    limit_hours_now = limit_hours
            else:
                limit_hours_now = limit_hours
                if (model_dir / "best.pth").exists():
                    command.append("--overwrite")             # leftovers of an attempt that never saved last.pth
            return command + ["--time-limit-hours", f"{limit_hours_now:g}"]
        return build

    for run in runs:
        if run["sanitize"]:
            sanitize_id, sanitize_command = run["sanitize"]
            if not any(s.id == sanitize_id for s in steps):
                add(sanitize_id, "sanitize", sanitize_command)
        add(f"train/{run['name']}", "train", training_command(run["name"], run["extra"], run["hours"], run["arch"]),
            done=training_done(run["name"]))

    # ---- white-box attacks (test split) against every baseline ----------------------------
    for arch in archs:
        for attack in cfg["white_box_attacks"]:
            add(f"attack/{arch}/{attack}", "attack",
                lambda arch=arch, attack=attack: ["-m", f"src.attacks.generate_{attack}", "--model", arch,
                                                  "--splits", "test"])
    if verification.get("datasets", True):
        add("verify/adversarial", "verify",
            lambda: ["-m", "src.evaluation.verify_datasets", "--expect-full", "--sample", "200"],
            fatal=False, attempts=1)

    # ---- evaluation ---------------------------------------------------------------------------
    def evaluation_done(name):
        """Finished = the marker is newer than the checkpoint AND was made with the adversarial datasets that exist now
        (generating the ViT attacks later makes the ResNet evaluations run again, to add the transfer results)."""
        def check():
            marker = RESULTS_DIR / "evaluation" / name / "complete.json"
            checkpoint = MODELS_DIR / name / "best.pth"
            if not (marker.exists() and checkpoint.exists() and marker.stat().st_mtime >= checkpoint.stat().st_mtime):
                return False
            try:
                recorded = json.loads(marker.read_text(encoding="utf-8")).get("adversarial_sources")
            except (OSError, json.JSONDecodeError):
                return False
            return recorded == adversarial_source_list()
        return check

    for run in runs:
        add(f"evaluate/{run['name']}", "evaluate",
            lambda run=run: ["-m", "src.evaluation.evaluate", "--model", run["arch"], "--checkpoint",
                             f"Models/{run['name']}/best.pth", "--model-tag", run["name"], *eval_extra],
            done=evaluation_done(run["name"]))

    # ---- report -------------------------------------------------------------------------------------
    add("report", "report", lambda: ["-m", "src.evaluation.report"])
    if verification.get("datasets", True):
        add("verify/raw_manifest", "verify",
            lambda: ["-m", "src.evaluation.verify_datasets", "--raw-manifest", "check"], fatal=False, attempts=1)
    return steps


# =========================================================
# RUNNING A STEP
# =========================================================

def run_command(argv, log_path, env):
    """Run python with argv, streaming the output to the console and to log_path. Returns the exit code."""
    process = subprocess.Popen(
        [sys.executable, "-u", *argv], cwd=str(PROJECT_ROOT), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    on_progress_line = False
    try:
        with open(log_path, "a", encoding="utf-8") as log:
            for line in process.stdout:
                line = line.rstrip("\n")
                if PROGRESS.search(line):
                    print("\r" + line[:150].ljust(150), end="", flush=True)
                    on_progress_line = True
                    continue
                if on_progress_line:
                    print()
                    on_progress_line = False
                print("   | " + line, flush=True)
                log.write(line + "\n")
                log.flush()
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        raise


def run_step(step, state, cfg, timing, env, status=None):
    """Run one step with retries. Returns True on success."""
    attempts = step.attempts or int(cfg["retries"])
    wait = float(cfg["retry_wait_seconds"])
    notifications = cfg.get("notifications")
    log_path = LOG_DIR / (step.id.replace("/", "__") + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    first_started = state.get(step.id).get("started") or datetime.now().isoformat(timespec="seconds")

    for attempt in range(1, attempts + 1):
        argv = step.command()
        log_event(f"START {step.id} (attempt {attempt}/{attempts}): python {' '.join(argv)}")
        state.update(step.id, status="running", started=first_started, attempts=state.get(step.id).get("attempts", 0) + 1)
        if status:
            status.set_current(step.id, attempt, attempts)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} attempt {attempt}/{attempts}: "
                      f"python {' '.join(argv)}\n")

        started = time.perf_counter()
        code = run_command(argv, log_path, env)
        seconds = time.perf_counter() - started
        timing.record(step.kind, step.id, seconds, f"attempt={attempt} return_code={code}")

        if code == 0:
            state.update(step.id, status="done", seconds=round(state.get(step.id).get("seconds", 0) + seconds, 1),
                         finished=datetime.now().isoformat(timespec="seconds"), return_code=0)
            log_event(f"DONE  {step.id} in {format_seconds(seconds)}")
            if status:
                status.set_current(None)
            if step.kind == "train":
                info = read_training_state(MODELS_DIR / step.id.split("/", 1)[1])
                send_notification(notifications, "training_done", f"Model trained: {step.id.split('/', 1)[1]}",
                                  f"Stopped by {info.get('stop_reason')} after {info.get('epochs_completed')} epochs, "
                                  f"best validation accuracy {info.get('best_val_acc', 0):.4f}.")
            return True

        state.update(step.id, status="failed", return_code=code,
                     seconds=round(state.get(step.id).get("seconds", 0) + seconds, 1))
        log_event(f"FAIL  {step.id}: exit code {code} after {format_seconds(seconds)} (log: {log_path})")
        if attempt < attempts:
            log_event(f"      retrying in {wait:g} s")
            time.sleep(wait)
    if status:
        status.set_current(None)
    send_notification(notifications, "step_failed", f"Pipeline step failed: {step.id}",
                      f"All {attempts} attempt(s) failed (exit code {code}). Log: {log_path}")
    return False


def keep_awake():
    """Ask the OS not to go to sleep while the pipeline runs. Returns an object to keep alive (or None)."""
    try:
        if platform.system() == "Windows":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)       # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            return True
        if platform.system() == "Darwin":
            return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except Exception as exc:
        print(f"[WARNING] could not prevent the computer from sleeping: {exc}")
    return None


def write_summary(steps, state):
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PIPELINE_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "kind", "status", "attempts", "seconds", "started", "finished"])
        for step in steps:
            s = state.get(step.id)
            status = "done" if step.is_done() else s.get("status", "pending")
            writer.writerow([step.id, step.kind, status, s.get("attempts", 0), s.get("seconds", ""),
                             s.get("started", ""), s.get("finished", "")])


# =========================================================
# MAIN
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Run the whole pipeline (data, training, attacks, evaluation, report).")
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pipeline.yaml"))
    parser.add_argument("--profile", default=None,
                        help="Hardware profile (configs/hardware.yaml). Default: detected automatically.")
    parser.add_argument("--list", action="store_true", help="Show the steps and their state, run nothing.")
    parser.add_argument("--models", choices=list(MODEL_GROUPS), default="resnet",
                        help="Which architectures to train, attack and evaluate: resnet (ResNet50, default), vit "
                             "(ViT-B/16) or all. Which configurations each one gets is set in configs/pipeline.yaml.")
    parser.add_argument("--only", default=None, metavar="REGEX", help="Run only the steps whose id matches.")
    parser.add_argument("--force", default=None, metavar="REGEX",
                        help="Run the matching steps again even if they are finished (not for training steps: delete "
                             "Models/<run> to retrain from scratch).")
    parser.add_argument("--extend-hours", type=float, default=0.0,
                        help="Continue models that ended on their time limit for this many more hours.")
    parser.add_argument("--download", action="store_true", help="Also run scripts.download_dataset first.")
    parser.add_argument("--no-keep-awake", action="store_true", help="Do not stop the computer from sleeping.")
    parser.add_argument("--estimate", action="store_true",
                        help="Only measure this machine and print the time estimate (python -m src.pipeline.estimate).")
    parser.add_argument("--budget-hours", type=float, default=None,
                        help="Measure first and warn if the expected time exceeds this many hours.")
    parser.add_argument("--strict-budget", action="store_true",
                        help="With --budget-hours: do not start if the plan is expected not to fit.")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    cfg = load_yaml(args.config)
    state = PipelineState(STATE_PATH)
    steps = build_steps(cfg, state, args)

    if args.list:
        for step in steps:
            s = state.get(step.id)
            status = "done" if step.is_done() else s.get("status", "pending")
            print(f"{status:<8} {step.id:<46} {format_seconds(s['seconds']) if s.get('seconds') else ''}")
        return 0

    if not args.download and not DATASET_ROOT.exists():
        print(f"ERROR: {DATASET_ROOT} not found. Download the dataset first (python -m scripts.download_dataset, "
              "or add --download).")
        return 1

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if args.profile:
        env["DEEPFAKE_PROFILE"] = args.profile
    only = re.compile(args.only) if args.only else None
    force = re.compile(args.force) if args.force else None
    timing = TimingLog(PIPELINE_DIR / "timings.csv")

    if args.estimate or args.budget_hours:
        from src.pipeline.estimate import run_estimate

        code = run_estimate(cfg, args.profile, args.budget_hours, models=args.models)
        if args.estimate:
            return code
        if code and args.strict_budget:
            print("Not starting: the plan is expected not to fit into the budget (--strict-budget).")
            return code

    awake = None if args.no_keep_awake else keep_awake()

    from src.utils.hardware import get_profile
    if args.profile:
        os.environ["DEEPFAKE_PROFILE"] = args.profile
    profile_name = get_profile()["name"]
    log_event(f"PIPELINE start | hardware profile: {profile_name} | steps: {len(steps)} | "
              f"retries: {cfg['retries']}")
    if not (PIPELINE_DIR / "estimate.json").exists():
        log_event("tip: python -m src.pipeline.estimate measures this machine and enables the time-left display")
    status = StatusWriter(steps, state, profile_name)
    status.start()
    log_event(f"live status: {PIPELINE_DIR / 'status.html'} (or: python -m src.pipeline.status --watch)")

    failed_fatal, failed_soft = None, []
    started = time.perf_counter()
    try:
        for step in steps:
            if only and not only.search(step.id):
                continue
            forced = bool(force and force.search(step.id) and step.kind != "train")
            if step.is_done() and not forced:
                state.update(step.id, status="done") if state.get(step.id).get("status") != "done" else None
                log_event(f"SKIP  {step.id} (already done)")
                continue
            if not run_step(step, state, cfg, timing, env, status):
                if step.fatal:
                    failed_fatal = step.id
                    break
                failed_soft.append(step.id)
    except KeyboardInterrupt:
        log_event("INTERRUPTED: run the same command again to continue from where it stopped")
        write_summary(steps, state)
        send_notification(cfg.get("notifications"), "interrupted", "Pipeline interrupted",
                          "Run the same command again to continue.")
        return 130
    finally:
        status.stop()
        if awake and hasattr(awake, "terminate"):
            awake.terminate()

    write_summary(steps, state)
    total = format_seconds(time.perf_counter() - started)
    if failed_fatal:
        log_event(f"PIPELINE STOPPED: step {failed_fatal} failed all attempts (see {LOG_DIR}). "
                  f"Fix the cause and run the same command again; finished work is kept. Time this run: {total}")
        send_notification(cfg.get("notifications"), "stopped", "Pipeline STOPPED",
                          f"Step {failed_fatal} failed all attempts. Time this run: {total}.")
        return 1
    if failed_soft:
        log_event(f"PIPELINE FINISHED with failed verification steps: {', '.join(failed_soft)}. Time: {total}")
        send_notification(cfg.get("notifications"), "finished", "Pipeline finished (with failed verifications)",
                          f"Failed verification steps: {', '.join(failed_soft)}. Time this run: {total}.")
        return 2
    log_event(f"PIPELINE FINISHED: everything done. Time this run: {total}. Report: results/evaluation/report/report.md")
    send_notification(cfg.get("notifications"), "finished", "Pipeline finished",
                      f"Everything is done. Time this run: {total}. Report: results/evaluation/report/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
