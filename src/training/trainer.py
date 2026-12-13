"""Training loop, validation, checkpointing and experiment bookkeeping."""

import os
import platform
import time
from datetime import datetime

import torch
import torch.nn as nn
from tqdm import tqdm

from src.data.datasets import CLASS_TO_IDX, get_dataloaders
from src.models.factory import create_model
from src.training.experiment import (
    create_experiment_dir,
    plot_history,
    read_training_state,
    save_json,
    save_yaml,
    write_history,
    write_training_state,
)
from src.training.metrics import classification_metrics
from src.utils.hardware import autocast_ctx, select_device
from src.utils.paths import resolve_path
from src.utils.seed import set_reproducibility


# =========================================================
# BUILDING BLOCKS
# =========================================================

def make_grad_scaler(enabled):
    # torch.amp.GradScaler exists from torch 2.3; older versions only have the cuda variant.
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_loss(name, num_classes):
    if name == "bce_with_logits":
        if num_classes != 1:
            raise ValueError("bce_with_logits requires model.num_classes = 1.")
        return nn.BCEWithLogitsLoss()
    if name == "cross_entropy":
        if num_classes != 2:
            raise ValueError("cross_entropy requires model.num_classes = 2.")
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unknown loss '{name}'. Use: bce_with_logits | cross_entropy.")


def build_optimizer(model, train_cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    name = str(train_cfg["optimizer"]).lower()
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=lr, momentum=float(train_cfg.get("momentum", 0.9)), weight_decay=weight_decay
        )
    raise ValueError(f"Unknown optimizer '{name}'. Use: adamw | adam | sgd.")


def build_scheduler(optimizer, train_cfg):
    cfg = train_cfg.get("scheduler") or {}
    name = str(cfg.get("name") or "none").lower()

    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min",
            factor=float(cfg.get("factor", 0.5)), patience=int(cfg.get("patience", 2)),
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_cfg["epochs"]))
    if name == "none":
        return None
    raise ValueError(f"Unknown scheduler '{name}'. Use: plateau | cosine | none.")


def prepare_targets(labels, loss_name, device):
    # BCEWithLogitsLoss expects float labels of shape (batch_size, 1).
    if loss_name == "bce_with_logits":
        return labels.float().unsqueeze(1).to(device)
    return labels.long().to(device)


def probabilities(outputs, loss_name):
    """Probability of class 1 (real), shape [B]."""
    if loss_name == "bce_with_logits":
        return torch.sigmoid(outputs).squeeze(1)
    return torch.softmax(outputs, dim=1)[:, 1]


def run_epoch(model, loader, criterion, loss_name, device, desc,
              optimizer=None, scaler=None, amp=False, batch_fn=None, amp_dtype="float16", channels_last=False,
              attack_fn=None, batch_stride=1, adv_ratio=None):
    """
    One pass over loader. Trains when an optimizer is given, otherwise evaluates.

    batch_fn(images, labels) -> images optionally rewrites a TRAINING batch (adversarial training; adv_ratio is the
    fraction it replaces, used to report the accuracy on the adversarial part alone as result['adv_acc']);
    evaluation batches are never modified, except by attack_fn (adversarial validation: every evaluated image is
    replaced by an adversarial example of the current model; batch_stride > 1 evaluates every n-th batch only).
    Loss and accuracy are accumulated on the device and read once at the end:
    a host synchronization per batch would stall the GPU (same numbers, faster).
    """
    training = optimizer is not None
    model.train(training)

    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    adv_correct = torch.zeros((), dtype=torch.long, device=device)
    adv_total = 0
    all_labels, all_probs = [], []

    with torch.set_grad_enabled(training):
        for batch_index, (images, labels) in enumerate(tqdm(loader, desc=desc, leave=False)):
            if not training and batch_index % batch_stride:
                continue
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            targets = prepare_targets(labels, loss_name, device)

            if training and batch_fn is not None:
                images = batch_fn(images, labels_dev)
            if not training and attack_fn is not None:
                with torch.enable_grad():
                    images = attack_fn(images, labels_dev)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            if training:
                optimizer.zero_grad()

            with autocast_ctx(device, amp, amp_dtype):
                outputs = model(images)
                loss = criterion(outputs, targets)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            probs = probabilities(outputs.detach().float(), loss_name)
            preds = (probs >= 0.5).long()

            total_loss += loss.detach().float() * images.size(0)
            correct += (preds == labels_dev).sum()
            total += labels.size(0)

            if training and batch_fn is not None and adv_ratio:
                adv_k = int(round(adv_ratio * labels.size(0)))      # same formula as the adversarial batch function
                if adv_k:
                    adv_correct += (preds[:adv_k] == labels_dev[:adv_k]).sum()
                    adv_total += adv_k

            if not training:
                all_labels.append(labels)
                all_probs.append(probs)

    result = {"loss": float(total_loss) / total, "acc": float(correct) / total}
    if adv_total:
        result["adv_acc"] = float(adv_correct) / adv_total
    if not training:
        result["labels"] = torch.cat(all_labels).numpy()
        result["probs"] = torch.cat(all_probs).cpu().numpy()
    return result


def save_checkpoint(path, payload):
    """Atomic save, so an interrupted run never leaves a partial checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


# =========================================================
# MAIN ENTRY
# =========================================================

def run_training(cfg, resume=False, overwrite=False, device=None):
    """
    Train one model as described by cfg (see configs/training/*.yaml).

    Writes:
        <model_dir>/best.pth      best model by validation accuracy (loadable by the attack pipeline)
        <model_dir>/last.pth      full training state for --resume
        <model_dir>/config.yaml   resolved configuration
        <results_dir>/experiment_NNN/{history.csv, metrics.json, config.yaml, plots/}

    Returns a summary dict.
    """
    model_cfg, data_cfg = cfg["model"], cfg["data"]
    train_cfg, out_cfg = cfg["train"], cfg["output"]

    name = model_cfg["name"]
    model_dir = resolve_path(out_cfg["model_dir"])
    results_dir = resolve_path(out_cfg["results_dir"])
    best_path, last_path = model_dir / "best.pth", model_dir / "last.pth"

    if resume:
        if not last_path.exists():
            raise FileNotFoundError(f"Cannot resume: {last_path} not found.")
    elif (best_path.exists() or last_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Checkpoints already exist in {model_dir}. Use --resume to continue, "
            "--overwrite to replace them, or --model-dir to write somewhere else."
        )

    seed = int(train_cfg["seed"])
    epochs = int(train_cfg["epochs"])
    loss_name = train_cfg["loss"]
    set_reproducibility(seed)

    device = device or select_device()
    use_amp = bool(train_cfg.get("amp")) and device.type == "cuda"
    amp_dtype = str(train_cfg.get("amp_dtype") or "float16")
    if amp_dtype not in ("float16", "bfloat16"):
        raise ValueError("train.amp_dtype must be float16 or bfloat16.")
    # Speed options of the hardware profile (CUDA only; they change the order of floating-point operations, not the
    # model): cuDNN picks the fastest convolution algorithms (no longer bit-reproducible), channels-last memory layout.
    if device.type == "cuda" and train_cfg.get("cudnn_benchmark"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    channels_last = bool(train_cfg.get("channels_last")) and device.type == "cuda" and model_cfg["name"] == "resnet50"

    state = torch.load(last_path, map_location="cpu", weights_only=True) if resume else None
    start_epoch = state["epoch"] if state else 0
    if state and state.get("model") != name:
        raise ValueError(f"{last_path} belongs to model '{state.get('model')}', not '{name}'.")

    print(f"Model: {name} | device: {device} | seed: {seed} | AMP: {use_amp}" + (f" ({amp_dtype})" if use_amp else "")
          + f" | batch size {data_cfg['batch_size']} | workers {data_cfg['num_workers']}")

    defense_cfg = cfg.get("defense") or {}
    noise_cfg = defense_cfg.get("gaussian_augmentation") or {}
    adv_cfg = defense_cfg.get("adversarial_training") or {}
    augmix_cfg = defense_cfg.get("augmix") or {}
    if noise_cfg.get("enabled"):
        print(f"Defense: Gaussian augmentation, sigmas {noise_cfg['sigmas_255']}/255, p={noise_cfg.get('probability', 0.5)}")
    if augmix_cfg.get("enabled"):
        print(f"Defense: AugMix (severity {augmix_cfg.get('severity', 3)}, width {augmix_cfg.get('mixture_width', 3)}, "
              f"depth {augmix_cfg.get('chain_depth', -1)}, all_ops {bool(augmix_cfg.get('all_ops', False))})")
    if data_cfg.get("exclude_list"):
        print(f"Defense: data sanitization, excluding the images flagged in {data_cfg['exclude_list']}")
    if adv_cfg.get("enabled"):
        print(f"Defense: adversarial training ({adv_cfg.get('attack', 'pgd')}, eps {adv_cfg['epsilon_255']}/255, "
              f"ratio {adv_cfg.get('adv_ratio', 0.5)}); train accuracy includes adversarial examples")

    train_loader, val_loader = get_dataloaders(
        {**data_cfg, "gaussian_augmentation": noise_cfg, "augmix": augmix_cfg}, seed + start_epoch
    )

    # Adversarial training can start from a trained baseline (defense.adversarial_training.init_from) instead of the
    # ImageNet weights: far cheaper and more stable than learning the task and robustness at once.
    init_path = None
    if adv_cfg.get("enabled") and adv_cfg.get("init_from") and not resume:
        candidate = resolve_path(adv_cfg["init_from"])
        if candidate.exists():
            init_path = candidate
        else:
            print(f"WARNING: adversarial-training init_from {candidate} not found; starting from the configured weights.")

    model = create_model(
        name,
        pretrained=bool(model_cfg.get("pretrained")) and not resume and init_path is None,
        num_classes=int(model_cfg["num_classes"]),
        head_dropout=model_cfg.get("head_dropout"),
        freeze_backbone=bool(model_cfg.get("freeze_backbone")),
        image_size=int(data_cfg["image_size"]),
    ).to(device)
    optimizer_cfg = train_cfg
    if init_path is not None:
        init_obj = torch.load(init_path, map_location="cpu", weights_only=True)
        model.load_state_dict(init_obj["model_state_dict"] if "model_state_dict" in init_obj else init_obj)
        lr_factor = float(adv_cfg.get("lr_factor", 1.0))
        optimizer_cfg = {**train_cfg, "lr": float(train_cfg["lr"]) * lr_factor}
        print(f"Adversarial training starts from {init_path} (lr {train_cfg['lr']:.3g} x {lr_factor:g})")
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    criterion = build_loss(loss_name, int(model_cfg["num_classes"]))
    optimizer = build_optimizer(model, optimizer_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    scaler = make_grad_scaler(use_amp and amp_dtype == "float16")     # bfloat16 needs no loss scaling

    batch_fn = None
    val_attack_fn = None
    val_stride = 1
    set_adv_epsilon = None
    set_val_epsilon = None
    advance_epsilon = None
    adv_epsilon = None                  # training epsilon (1/255 units) of the current epoch
    epochs_at_level = 0                 # epochs already trained at adv_epsilon
    adv_ratio = None
    if adv_cfg.get("enabled"):
        from src.data.transforms import NORM_PRESETS
        from src.defenses.adversarial_training import (
            advance_epsilon, advance_threshold, build_adversarial_batch_fn, build_validation_attack_fn,
            initial_epsilon, ramp_levels,
        )

        mean, std = NORM_PRESETS[data_cfg["norm"]]
        adv_ratio = float(adv_cfg.get("adv_ratio", 0.5))
        raw_batch_fn = build_adversarial_batch_fn(model, adv_cfg, mean, std, int(model_cfg["num_classes"]))
        set_adv_epsilon = raw_batch_fn.set_epsilon
        adv_epsilon = initial_epsilon(adv_cfg)
        ramp_cfg = adv_cfg.get("epsilon_ramp") or {}
        if ramp_cfg.get("enabled"):
            max_level = ramp_cfg.get("max_epochs_per_level")
            levels = ramp_levels(adv_cfg)
            targets = [round(advance_threshold(adv_cfg, level), 3) for level in levels[:-1]]
            forced = f" or after {max_level} epochs per level" if max_level else " (no forced advance)"
            print(f"Adversarial epsilon curriculum: levels {[round(v, 3) for v in levels]} (/255); a level is left only "
                  f"once the adversarial validation accuracy at that epsilon has reached its target {targets}{forced}")
        raw_val_fn = None
        if adv_cfg.get("robust_validation"):
            raw_val_fn = build_validation_attack_fn(model, adv_cfg, mean, std, int(model_cfg["num_classes"]))
            set_val_epsilon = raw_val_fn.set_epsilon
            val_stride = max(1, int(adv_cfg.get("val_stride", 3)))
            val_eps = adv_cfg.get("val_epsilon_255")
            val_eps_text = "the current training epsilon" if val_eps is None else f"{val_eps}/255"
            print(f"Adversarial validation: PGD eps = {val_eps_text}, {adv_cfg.get('val_iterations', 10)} iterations on "
                  f"1 of every {val_stride} validation batches; best.pth = best mean of clean and adversarial "
                  f"validation accuracy within the current epsilon level")
        if use_amp and amp_dtype == "bfloat16":
            # bf16 has the range of fp32, so the attack's input gradients do not underflow; fp16 would need loss scaling.
            def batch_fn(images, labels):
                with autocast_ctx(device, True, "bfloat16"):
                    return raw_batch_fn(images, labels)

            if raw_val_fn is not None:
                def val_attack_fn(images, labels):
                    with autocast_ctx(device, True, "bfloat16"):
                        return raw_val_fn(images, labels)
        else:
            batch_fn = raw_batch_fn
            val_attack_fn = raw_val_fn

    # Stopping rules. Plateau: no meaningful gain for `patience` epochs, but never before min_epochs AND min_minutes of
    # training (so a short run is never cut off). Time limit: total training time of the model, summed over resumed
    # sessions; the run ends cleanly at the last saved checkpoint.
    stop_cfg = train_cfg.get("early_stopping") or {}
    patience = stop_cfg.get("patience")
    min_delta = float(stop_cfg.get("min_delta") or 0.0)              # gain in validation accuracy that counts
    loss_delta = float(stop_cfg.get("loss_rel_delta") or 0.0)        # relative drop in validation loss that counts
    min_epochs = int(stop_cfg.get("min_epochs") or 0)
    min_seconds = 60.0 * float(stop_cfg.get("min_minutes") or 0.0)
    time_limit_hours = train_cfg.get("time_limit_hours")
    time_limit = None if time_limit_hours in (None, 0) else 3600.0 * float(time_limit_hours)

    best_val_acc, best_epoch, best_metrics = float("-inf"), 0, None
    best_score = float("-inf")          # selection score: clean val acc, or mean of clean and adversarial val acc
    plateau_acc, plateau_loss = float("-inf"), float("inf")
    epochs_without_improvement = 0
    elapsed_before = 0.0
    history = []

    if state:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and state.get("scheduler_state_dict"):
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
        best_val_acc = state["best_val_acc"]
        best_score = state.get("best_score", best_val_acc)
        if adv_epsilon is not None:
            adv_epsilon = float(state.get("adv_epsilon") or adv_epsilon)
            epochs_at_level = int(state.get("epochs_at_level") or 0)
        best_epoch = state["best_epoch"]
        best_metrics = state["best_metrics"]
        plateau_acc = state.get("plateau_val_acc", best_val_acc)
        plateau_loss = state.get("plateau_val_loss", float("inf"))
        epochs_without_improvement = state["epochs_without_improvement"]
        elapsed_before = float(state.get("elapsed_seconds", sum(r.get("epoch_seconds", 0) for r in state["history"])))
        history = state["history"]
        experiment_dir = results_dir / state["experiment"]
        (experiment_dir / "plots").mkdir(parents=True, exist_ok=True)
        previous = read_training_state(model_dir)
        if previous.get("stop_reason") == "plateau":
            epochs_without_improvement = 0            # continuing a run that stopped on a plateau: fresh patience
        print(f"Resuming {experiment_dir.name} from epoch {start_epoch} "
              f"({elapsed_before / 60:.1f} min of training so far)")
    else:
        experiment_dir = create_experiment_dir(results_dir)
        print(f"Experiment: {experiment_dir}")

    save_yaml(model_dir / "config.yaml", cfg)
    save_yaml(experiment_dir / "config.yaml", cfg)

    started = datetime.now().isoformat(timespec="seconds")
    session_start = time.perf_counter()
    stop_reason = None
    val_metrics = best_metrics

    def elapsed_seconds():
        return elapsed_before + (time.perf_counter() - session_start)

    def write_state(status):
        write_training_state(model_dir, {
            "status": status, "stop_reason": stop_reason, "epochs_completed": history[-1]["epoch"] if history else 0,
            "max_epochs": epochs, "elapsed_seconds": round(elapsed_seconds(), 1), "time_limit_hours": time_limit_hours,
            "best_epoch": best_epoch, "best_val_acc": best_val_acc,
        })

    write_state("running")

    for epoch in range(start_epoch + 1, epochs + 1):
        # With adversarial training no epoch is started that would not fit in the limit (epochs are long).
        next_epoch_fits = not (adv_cfg.get("enabled") and history
                               and elapsed_seconds() + history[-1]["epoch_seconds"] > (time_limit or float("inf")))
        if time_limit is not None and (elapsed_seconds() >= time_limit or not next_epoch_fits):
            stop_reason = "time_limit"
            print(f"Time limit reached ({elapsed_seconds() / 3600:.2f} h of {time_limit / 3600:g} h): stopping at the "
                  f"last checkpoint (epoch {epoch - 1}). Continue later with --resume --time-limit-hours <more>.")
            break

        t0 = time.time()
        if set_adv_epsilon is not None:
            set_adv_epsilon(adv_epsilon)
            if set_val_epsilon is not None:
                set_val_epsilon(adv_epsilon)
            print(f"Epoch {epoch}: adversarial training epsilon {adv_epsilon:.2f}/255 "
                  f"(epoch {epochs_at_level + 1} at this level; target adversarial validation accuracy "
                  f"{advance_threshold(adv_cfg, adv_epsilon):.3f})")
        train = run_epoch(model, train_loader, criterion, loss_name, device,
                          f"Epoch {epoch}/{epochs} train", optimizer, scaler, use_amp, batch_fn, amp_dtype,
                          channels_last, adv_ratio=adv_ratio)
        train_seconds = time.time() - t0
        val = run_epoch(model, val_loader, criterion, loss_name, device,
                        f"Epoch {epoch}/{epochs} valid", amp=use_amp, amp_dtype=amp_dtype,
                        channels_last=channels_last)
        val_metrics = classification_metrics(val["labels"], val["probs"])

        adv_val = None
        score, sched_loss = val_metrics["accuracy"], val["loss"]
        if val_attack_fn is not None:
            adv_val = run_epoch(model, val_loader, criterion, loss_name, device,
                                f"Epoch {epoch}/{epochs} adv-valid", amp=use_amp, amp_dtype=amp_dtype,
                                channels_last=channels_last, attack_fn=val_attack_fn, batch_stride=val_stride)
            score = 0.5 * (val_metrics["accuracy"] + adv_val["acc"])
            sched_loss = 0.5 * (val["loss"] + adv_val["loss"])

        lr = optimizer.param_groups[0]["lr"]
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(sched_loss)
        elif scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch, "lr": lr,
            "train_loss": train["loss"], "train_acc": train["acc"],
            "val_loss": val["loss"], "val_acc": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"], "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"], "val_roc_auc": val_metrics["roc_auc"],
            "epoch_seconds": round(time.time() - t0, 1),
            "train_seconds": round(train_seconds, 1),
            "val_seconds": round(time.time() - t0 - train_seconds, 1),
            "elapsed_seconds": round(elapsed_seconds(), 1),
        }
        if adv_val is not None:
            row.update({"val_adv_loss": adv_val["loss"], "val_adv_acc": adv_val["acc"], "val_score": score})
        if adv_epsilon is not None:
            row["adv_epsilon_255"] = adv_epsilon
            if "adv_acc" in train:
                row["train_adv_acc"] = train["adv_acc"]
        history.append(row)
        write_history(experiment_dir / "history.csv", history)

        print(
            f"Epoch [{epoch}/{epochs}] | "
            f"Train Loss: {train['loss']:.4f}, Train Acc: {train['acc']:.4f} | "
            + (f"Train Adv Acc: {train['adv_acc']:.4f} | " if "adv_acc" in train else "")
            + f"Val Loss: {val['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f} | "
            + (f"Adv Val Acc: {adv_val['acc']:.4f} (score {score:.4f}) | " if adv_val is not None else "")
            + f"P: {val_metrics['precision']:.4f} R: {val_metrics['recall']:.4f} "
            f"F1: {val_metrics['f1']:.4f} | {row['epoch_seconds']:.0f} s"
        )

        if score > best_score:
            best_score = score
            best_val_acc, best_epoch, best_metrics = val_metrics["accuracy"], epoch, val_metrics
            save_checkpoint(best_path, {
                "model": name, "epoch": epoch, "val_acc": best_val_acc,
                "model_state_dict": model.state_dict(),
            })
            print(f"--> Saved new best model (Val Acc: {best_val_acc:.4f}"
                  + (f", Adv Val Acc: {adv_val['acc']:.4f}" if adv_val is not None else "") + ")")

        # Plateau bookkeeping: a gain in the score (accuracy) OR in validation loss resets the patience.
        if score > plateau_acc + min_delta or sched_loss < plateau_loss * (1.0 - loss_delta):
            plateau_acc = max(plateau_acc, score)
            plateau_loss = min(plateau_loss, sched_loss)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if advance_epsilon is not None:
            previous_epsilon = adv_epsilon
            adv_epsilon, epochs_at_level, reason = advance_epsilon(
                adv_cfg, adv_epsilon, epochs_at_level, adv_val["acc"] if adv_val is not None else train.get("adv_acc"))
            if reason:
                print(f"--> Epsilon {previous_epsilon:g}/255 "
                      + ("learned" if reason == "learned" else "not learned after the maximum number of epochs")
                      + f": the next epoch trains with {adv_epsilon:g}/255")
                # Scores of different epsilons are not comparable: best.pth is chosen within the current level, so the
                # first epoch of the new level replaces it (and the plateau counters restart).
                best_score = float("-inf")
                plateau_acc, plateau_loss = float("-inf"), float("inf")
                epochs_without_improvement = 0

        save_checkpoint(last_path, {
            "model": name, "epoch": epoch, "experiment": experiment_dir.name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "best_val_acc": best_val_acc, "best_epoch": best_epoch, "best_metrics": best_metrics,
            "best_score": best_score,
            "adv_epsilon": adv_epsilon, "epochs_at_level": epochs_at_level,
            "plateau_val_acc": plateau_acc, "plateau_val_loss": plateau_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "elapsed_seconds": elapsed_seconds(),
            "history": history,
        })
        write_state("running")

        if (patience is not None and epochs_without_improvement >= int(patience)
                and epoch >= min_epochs and elapsed_seconds() >= min_seconds
                and (adv_epsilon is None or adv_epsilon >= float(adv_cfg["epsilon_255"]))):     # not before the final epsilon
            stop_reason = "plateau"
            print(f"Plateau: no meaningful improvement for {epochs_without_improvement} epochs "
                  f"(after {elapsed_seconds() / 60:.0f} min): stopping.")
            break

    if stop_reason is None:
        stop_reason = "max_epochs"
    write_state("completed")
    stopped_early = stop_reason in ("plateau", "time_limit")

    save_json(experiment_dir / "metrics.json", {
        "experiment": experiment_dir.name,
        "model": name,
        "seed": seed,
        "device": str(device),
        "hardware_profile": cfg.get("hardware_profile"),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "training_seconds": round(elapsed_seconds(), 1),
        "class_to_idx": CLASS_TO_IDX,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_metrics": best_metrics,
        "last_val_metrics": val_metrics,
        "checkpoints": {"best": str(best_path), "last": str(last_path)},
        "config": cfg,
    })

    if history:
        plot_history(history, experiment_dir / "plots")

    return {
        "experiment_dir": experiment_dir,
        "model_dir": model_dir,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "history": history,
        "stop_reason": stop_reason,
        "training_seconds": elapsed_seconds(),
    }
