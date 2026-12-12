# DeepFake Enigma - Roadmap

Status: all five steps are implemented and were run on another computer; Step 6 (extension: 256x256 inputs, test split,
black-box attacks, sanitization, AugMix, unified evaluation) is implemented but has not been run yet. The torch-free part
of it (the valid/test split) was tested on synthetic data. Checklists: `docs/step_N_checks.md` (Step 6: `docs/step_5_checks.md`).

What is left to do, decisions still open and the invariants to preserve: `docs/handoff.md`.

Rules that apply to every step:
- Work in the order below; each step ends with a verification gate and waits for approval.
- The original dataset (`Data/Raw_dat/rvf10k`) is never modified.
- Existing FGSM, PGD and Gaussian datasets are never deleted or overwritten.
- Corrupted, adversarial and poisoned datasets stay in separate directories.
- All paths use `pathlib` and are relative to the project root; no absolute paths in code.
- Configuration lives in `configs/`, not in Python files.
- Every step provides complete files, exact destination paths and PowerShell commands (Conda env `AML_project`).
- Nothing is reported as "verified" unless the check was actually run and its output reviewed.
- The development workspace has no `Data/` or `Models/`, so checks that need data are delivered as scripts and run on the user's machine.
- Tidiness: only files that are actually used are created. No dummy checkpoints, no placeholder or
  empty packages/folders (`poisoning/`, `defenses/`, `results/`, `Models/<model>/` are created only
  when their step needs them or when a script first writes to them), no duplicate test scripts.

---

## Target structure

```text
DeepFake_Enigma/
├── configs/
│   ├── training/            resnet50.yaml, vit_b_16.yaml (incl. the `defense:` section)
│   ├── corruptions.yaml
│   ├── attacks.yaml
│   ├── poisoning.yaml
│   └── models.yaml          attack/evaluation-side model settings (was config.yaml)
├── Data/                    layout unchanged
│   ├── Raw_dat/rvf10k/{train,valid}/{fake,real}
│   ├── Corrupted_dat/       Gaussian, Gaussian_Blur, JPEG_Compression, Brightness,
│   │                        Contrast, Motion_Blur, Occlusion
│   ├── Adversarial_dat/     FGSM, PGD, BIM, MI_FGSM  /<model>/
│   └── Poisoned_dat/        Label_Flipping, Backdoor
├── Models/                  (renamed from "checkpoints")
│   ├── resnet50/            best.pth, last.pth, config.yaml
│   └── vit_b_16/            best.pth, last.pth, config.yaml
├── results/
│   ├── training/<model>/experiment_001/   history.csv, metrics.json, config.yaml, plots/
│   └── evaluation/          <model_tag>/ (clean.json, robustness.csv, backdoor.csv), report/ (tables, plots, report.md)
├── src/
│   ├── utils/               paths, config, seed, io, metadata
│   ├── data/                transforms, datasets
│   ├── models/              factory, resnet50, vit_b_16
│   ├── training/            train, trainer, metrics, experiment
│   ├── corruptions/         methods, generate_corruptions
│   ├── attacks/             attack_methods, engine, generate_*.py
│   ├── poisoning/           generate_poisoned
│   ├── defenses/            gaussian_augmentation, adversarial_training
│   └── evaluation/          evaluate, report, verify_training, verify_datasets, verify_poisoning
├── docs/                    step_N_checks.md, open_questions.md
├── scripts/                 download_dataset.py
├── tests/                   test_attack_methods.py (existing)
├── requirements.txt
└── README.md
```

Decision recorded: the former `checkpoints/` folder is now `Models/`. This replaces the previous
conventions (`checkpoints/best_resnet_deepfake.pth`, `Models/best_resnet_deepfake.pth`). Dummy
checkpoints are not used: the real trained model is used for everything. The existing `best_resnet_deepfake.pth` is copied (not deleted) to
`Models/resnet50/best.pth`; its SHA-256 does not change, so existing adversarial metadata stays valid.

Other decisions already taken:
- ViT-B/16 = torchvision `vit_b_16`, ImageNet mean/std, 224x224, single-logit head.
- No test split for now: only `train` and `valid`; `split="test"` raises a clear error until defined.
- New corruptions are saved as PNG (JPEG for the JPEG corruption) at native 256x256, like the existing Gaussian set.
- Training defaults preserved from the current code (AdamW lr 1e-4 wd 1e-4, ReduceLROnPlateau min/0.5/2,
  BCEWithLogits, flip + ColorJitter, batch 32, 10 epochs, best by val accuracy).
- AMP and early stopping are off by default (parity with current behavior); seed 42.

---

## Step 1 - Project structure (implemented, waiting for verification on the user's machine)

Goal: create the new layout and move existing code into it with working imports. No new features.
What to run and check: `docs/step_1_checks.md`.

Tasks
- [x] Create only the folders that receive files now: `configs/`, `scripts/`, `tests/`, and the
      `src/` packages used in this step (namespace packages, no empty `__init__.py` files).
- [x] `src/utils/`: `paths.py`, `config.py`, `seed.py`, `io.py`, `metadata.py` (helpers extracted from
      `attack_common.py` and `generate_gaussian.py`, duplicates removed).
- [x] Move and re-import existing files:
      - `attack_methods.py`, `generate_fgsm.py`, `generate_pgd.py` -> `src/attacks/` (imports fixed to package style)
      - `attack_common.py` -> split into `utils/*`, `models/factory.py`, `attacks/engine.py`
      - `attack_config.py` -> `utils/paths.py` + `configs/attacks.yaml`
      - `evaluate_robustness.py` -> `src/evaluation/robustness.py` -> `evaluate.py` (Step 4), `verify_dataset.py` -> `src/evaluation/`
      - `check_gaussian.py` -> merged into `verify_datasets.py`
      - `download_dataset.py` -> `scripts/`
      - `test_attack_methods.py` -> `tests/`
      - `config.yaml` -> `configs/models.yaml` (checkpoint path updated to `Models/resnet50/best.pth`)
      - `make_dummy_checkpoints.py` and `config_dummy.yaml` -> removed (no longer needed)
      - `generate_gaussian.py` -> `src/corruptions/` (it is a corruption, not an attack; folded into the
        unified corruption generator `generate_corruptions.py` in Step 3)
      - `main.py`, `training.py` were replaced in Step 2 by `src/training/` and `src/models/resnet50.py`
- [x] Unified metadata schema (superset of Gaussian and adversarial columns); old `metadata.csv`
      files are backed up as `.bak` before the first rewrite.
- [x] Update `requirements.txt` (timm removed) and `README.md` with the new commands.
- [x] `.gitignore` patterns anchored (`/Data/`, `/Models/`, ...) so `src/data/` and `src/models/` are not ignored.
- [x] `generate_fgsm` and `generate_pgd` keep the same settings, seeds and signatures as before, so
      existing outputs are recognized as up to date (not checked against real data yet).

Verification gate
- Done in the dev workspace (no torch, no data): all modules byte-compile; the torch-free modules
  import; `generate_gaussian` and `verify_datasets` `--help` run; Gaussian seeds and ids match the
  original formulas.
- To run on the user's machine (`AML_project`):
- `python -c "import src.utils.paths, src.attacks.engine"` imports without errors.
- `python -m src.attacks.generate_fgsm --help` and `generate_pgd --help` run.
- `python -m tests.test_attack_methods` passes.
- On the user's machine, with the real model: `generate_fgsm`/`generate_pgd --limit 4` writing to a
  temporary `--output-root` run and `verify_datasets` reports OK on it (existing datasets untouched).
- File tree matches the target structure and contains no unused files.

---

## Step 2 - Data and model download, initial training pipeline (implemented, not yet run)

Goal: reproducible acquisition of data/weights and a clean ResNet50 training run.
What to run and check: `docs/step_2_checks.md`.

Tasks
- [x] `scripts/download_dataset.py`: RVF10K via kagglehub into `Data/Raw_dat`; skips if present.
      (Layout validation is part of `verify_training`; the download itself was not tested against Kaggle.)
- [x] Pretrained ImageNet weights (ResNet50, ViT-B/16) are fetched and cached by torchvision on first
      use through the model factory, so no separate download script is created.
- [x] `src/data/transforms.py`: `NORM_PRESETS` and `build_transforms` (train: flip + ColorJitter as before; eval: none).
- [x] `src/data/datasets.py`: class mapping asserted as `fake=0, real=1`, `get_dataloaders`,
      seeded generator and worker init, configurable batch size and workers, `data.train_root` hook for a
      future poisoned/corrupted train set while validation always uses the clean raw `valid` split.
- [x] `src/models/`: `factory.py` (`create_model`, `build_model`, `load_model` accepting raw and wrapped
      checkpoints, `SingleLogitAdapter`), `resnet50.py` (existing head), `vit_b_16.py` (builder, not trained yet).
- [x] `src/training/`: `train.py` CLI (`--model`, `--config`, `--resume`, `--overwrite`, overrides), `trainer.py`
      (train/val loops, optional AMP, scheduler, early stopping, best + last checkpoints, resume),
      `metrics.py` (accuracy, precision, recall, F1, ROC-AUC, confusion matrix, per-class; once per epoch),
      `experiment.py` (auto-numbered `experiment_NNN`, config snapshot, `history.csv`, `metrics.json`, plots).
- [x] `configs/training/resnet50.yaml` and `vit_b_16.yaml` with all hyperparameters from the original request.
- [x] `src/evaluation/verify_training.py`: 14 checks (11 for the training pipeline, 3 for the Step 4 defenses) including
      a 1-epoch smoke run, resume, reproducibility and consistency with `configs/models.yaml`; everything is written
      to a temporary folder.
- [x] `main.py` and `training.py` removed (their behavior lives in `src/training/` and `src/models/resnet50.py`).

Verification gate
- `python -m src.evaluation.verify_training --model resnet50` (and `vit_b_16 --limit 4`) passes on the user's machine.
- No full training is launched automatically.

Checkpoint handling: the trained model is at `checkpoints/best_resnet_deepfake.pth`. Step 1 renames
the folder `checkpoints/` to `Models/`; the model is then copied to `Models/resnet50/best.pth`
(the original file is kept until you confirm the copy works, then you can delete it). No retraining.

---

## Step 3 - Corruptions, adversarial attacks and poisoning (implemented; partly tested on synthetic data)

What to run and check: `docs/step_3_checks.md`.

### 3a. Corruptions
- [x] `src/corruptions/methods.py`: Gaussian noise (existing numpy RNG and seed formula preserved),
      Gaussian blur (3, 5, 7), JPEG (90, 70, 50, 30), brightness and contrast (0.6, 0.8, 1.2, 1.4),
      motion blur (5, 9, 15, random direction per image), random occlusion (5, 10, 20 % of area, black square).
- [x] `generate_corruptions.py` (replaces `generate_gaussian.py`): `--corruption {name...|all}`, `--splits`,
      `--levels`, `--limit`, `--overwrite`, resume, per-image metadata, safe atomic writes.
- [x] Output under `Data/Corrupted_dat/<Name>/<param_dir>/<split>/<class>/` with the folder names from the spec;
      JPEG_Compression stores real `.jpg` files (the encoded bytes, no second encode), everything else PNG.
- [x] Verification in `verify_datasets`: counts (`--expect-full`), readability, dimensions, RGB, class distribution,
      metadata completeness, duplicates/missing, reproducibility (`--check-reproducible N`), original dataset unchanged
      (`--raw-manifest write|check`), JPEG quantization vs stated quality, noise scaling (std of the difference).

### 3b. Adversarial attacks (BIM and MI-FGSM added; FGSM and PGD kept)
- [x] `attack_methods.py`: BIM and MI-FGSM, checked by extending the existing `tests/test_attack_methods.py`
      (no new test file).
- [x] `generate_bim.py`, `generate_mi_fgsm.py` on the shared engine, for ResNet50 and ViT-B/16.
- [x] Conservative default grids (editable in `configs/attacks.yaml`, L-infinity, untargeted):
      - BIM: epsilon 2, 4, 8 (/255), 10 iterations, step 1/255, no random start (same grid as the
        existing PGD 10-iteration runs, so results are directly comparable).
      - MI-FGSM: epsilon 2, 4, 8 (/255), 10 iterations, step 1/255, momentum decay mu = 1.0.
- [x] Same quantization (L-infinity bound holds for the saved PNG) and metadata as FGSM/PGD.
- [x] Optional attacks (DeepFool, C&W, Square) were declined by the user and are not planned.

### 3c. Poisoning (training-time)
- [x] `src/poisoning/generate_poisoned.py --method label_flipping`: 5, 10, 20, 30 % of each class moved to the
      opposite class, nested selection (the 5 % set is inside the 10 % set, ...), written to
      `Data/Poisoned_dat/Label_Flipping/rate_N/train/`, every image listed in `metadata.csv`; no validation data.
- [x] `--method backdoor`, conservative defaults (editable in `configs/poisoning.yaml`): 4x4 white patch
      in the bottom-right corner of the 256x256 image, target class `real`, poison rates 1, 5, 10 %
      of the train set taken from the `fake` class and relabelled; `Backdoor/triggered_valid/` holds the trigger on
      every validation image (true labels kept) for the attack success rate in Step 4.
- [x] Training reads a poisoned set with `--train-root` (validation stays on the clean raw split); `--run-name`
      keeps the models and results of each experiment separate.
- [x] `src/evaluation/verify_poisoning.py`.

Verification gate
- `verify_datasets` and `verify_poisoning` pass on the user's machine; Gaussian blur and motion blur (OpenCV)
  and the BIM/MI-FGSM generators have not been run at all yet.
- The values above are placeholders you can change in `configs/` before generating anything.

---

## Step 4 - Defenses and evaluation (implemented; report tested on fake results only)

What to run and check: `docs/step_4_checks.md`.

- [x] Gaussian corruption augmentation (`src/defenses/gaussian_augmentation.py`): `--gaussian-augmentation`,
      noise added to training images only (sigma drawn from the configured list, probability 0.5).
- [x] Adversarial training (`src/defenses/adversarial_training.py`): `--adversarial-training`, PGD (or FGSM)
      examples against the current model replace part of every training batch; train split only.
- [x] Clean evaluation of every trained model on `valid` (`evaluate.py`: accuracy, precision, recall, F1,
      ROC-AUC, confusion matrix).
- [x] Robustness evaluation on corrupted and adversarial datasets, and backdoor attack success rate for
      poisoned-trained models (`evaluate.py`, replaces `robustness.py`).
- [x] Cross-model transferability using the self/transfer labels (white-box vs another checkpoint's examples).
- [x] Comparison tables (CSV) and plots in `results/evaluation/report/` (`report.py`).

Verification gate
- Evaluation outputs cover every dataset/model pair; counts match the generation metadata.

---

## Step 5 - Overview (implemented)

- [x] Final experimental report: `python -m src.evaluation.report` also writes `results/evaluation/report/report.md`
      from the real results (datasets and counts, training runs, clean performance, robustness, transferability,
      defenses, backdoor, figures, reproducibility notes). It is generated, so it always matches the results.
- [x] `README.md` rewritten: purpose, setup, layout, end-to-end workflow, design rules, known limitations.
- [x] Final consistency review of the whole repository (below).

### Final review: what was found and fixed

A read-only review of every file (checked for runtime errors, data leakage, reproducibility, doc/code mismatches,
duplicated code) found no crash in the call chains between modules, and these issues, all fixed:

- `best.pth` was never written if the first epoch's accuracy was 0 (best accuracy now starts at -inf).
- `--checkpoint` without `--model-tag` would have written into (and regenerated) the baseline's folders; it is now an
  error, and the attack engine refuses to overwrite images generated with a different checkpoint without `--overwrite`.
- Training images were decoded without EXIF correction while attacks/evaluation corrected it; training now uses the
  same decoder and the same file extensions (and `verify_training` compares against the shared loader).
- Gaussian augmentation added noise after the resize, unlike the Gaussian corruption dataset; it now works on the
  native-resolution image before the resize and rounds to 8 bits, like the dataset.
- Backdoor runs need `--horizontal-flip 0 --color-jitter 0` (a flip moves the trigger); flags and docs added.
- Epsilons below 1/255 or fractional were silently saved as no-op/weaker images; they are now rejected.
- Corruption regeneration with another seed overwrote files in place; it is now refused without `--overwrite`.
- A final training batch of one image (BatchNorm) is dropped; relative `--output-root` is relative to the project
  root; the whole `Data/Raw_dat` is protected from outputs; backdoor poisoned rows are checked to come from the
  non-target class; `evaluate` guards an empty backdoor set; the dataset download warns when the layout differs.
- Duplicated/dead code removed (unused torch Gaussian helper, duplicate `level_of`, unused imports and packages);
  `requirements.txt` has minimum versions; stale docs and PowerShell-fragile commands corrected.

Known and accepted: 8-bit adversarial examples, resume does not restore the exact random state, and the untuned ViT and
defense settings. ("No test split" was accepted here originally; Step 6 adds one.)

---

## Step 6 - Extension: 256x256, test split, black-box attacks, sanitization, AugMix (implemented, not yet run)

What to run and check: `docs/step_5_checks.md` (named after the request; Step 5 above has no checklist of its own).
Steps 1 to 5 were run on another computer and are assumed to work; this step was written without being able to run it.

Decisions taken (user answers):
- Input size 256x256 everywhere (native size of RVF10K); models are trained again at 256 from the ImageNet weights
  (ViT position embeddings interpolated 14x14 -> 16x16). Existing 224 checkpoints and adversarial datasets become obsolete;
  the evaluation skips adversarial images of another input size.
- Test split = half of the raw `valid` folder (fixed seed, per class, manifest `Data/Splits/valid_test_split.json`, nothing
  copied). `valid` = the other half (checkpoint selection). All reported results use `test`; generators default to `--splits test`.
- Black-box defaults: epsilon 8/255 (L-infinity), 1000 queries per image, 100 test images (50 per class), configurable.
- Sanitization removes the suspects from the poisoned set and retrains, for backdoor (same rate as the backdoor model) and
  for label flipping. Seven configurations on ResNet50; ViT-B/16 as baseline (transferability).

Tasks
- [x] `src/data/splits.py`; `discover_images`, `build_dataset`, evaluation and verification understand `test`.
- [x] ViT-B/16 at 256 (`resize_pos_embedding`); configs, defaults and batch sizes for a 6 GB GPU (AMP on, ResNet50 batch 32,
      ViT 16, attacks/evaluation 16).
- [x] Black-box attacks: `src/attacks/blackbox.py` (oracles with query accounting; finite differences, NES, boundary
      attack), `src/attacks/run_blackbox.py` (image selection, per-image results with queries, success, L-infinity/L2, time;
      adversarial PNGs; per-image cache), settings in `configs/attacks.yaml`.
- [x] AugMix defense (`src/defenses/augmix.py`, `--augmix`).
- [x] Data sanitization (`src/defenses/sanitize.py`: confident-learning label-noise detection and activation clustering,
      `--exclude-list` in training).
- [x] Evaluation: clean/corruption/white-box/transfer/black-box/backdoor on the test split, attack success rate and perturbed
      confusion matrix, model size / inference time / FLOPs (`src/evaluation/efficiency.py`), `--smoke` and `--limit` options.
- [x] Report: black-box, sanitization, sanitized-vs-poisoned, efficiency/overhead tables and plots, confusion matrices.
- [x] Tests: black-box checks in `tests/test_attack_methods.py`; five new checks in `verify_training`.

Not done on purpose: the Jensen-Shannon loss of AugMix; any automatic launch of training or full evaluations.

### Step 6b - Hardware profiles, stopping rules, overnight pipeline (implemented, not yet run)

- [x] `configs/hardware.yaml` + `src/utils/hardware.py`: profiles `rtx3060_6gb`, `cuda_mid`, `l40s_48gb`, `apple_silicon` (alias
      `mac_pro`, MPS), `cpu`; automatic detection, `--profile` / `DEEPFAKE_PROFILE`; batch size, workers, fp16/bf16, learning-rate
      scaling; MPS-safe code paths (no float64, CPU generators).
- [x] Training stops on a lenient plateau (patience 6, never before 8 epochs and 20 min) or on a total time limit (1 h, baseline
      2 h), always at the last checkpoint; `training_state.json`, resumable and extendable (`--resume --time-limit-hours N`).
- [x] `src/pipeline/run_all.py` + `configs/pipeline.yaml`: all steps per architecture (`--models resnet|vit|all`, configurations and poison rates
      per architecture in the config; ResNet50 first), 3 attempts per
      step with automatic resume, rerun-to-continue, logs and timings (pipeline, per-epoch history, per-component evaluation).
- [x] Corruptions are generated for `train`, `valid` and `test` by the pipeline.
- [x] Per-image predictions (`predictions.csv.gz`), bootstrap confidence intervals and paired McNemar tests against the baseline
      (`src/evaluation/analysis.py`, `significance.py`; Holm-adjusted); multiple training seeds were left out (too much compute).
- [x] `src/pipeline/estimate.py` (measured time estimate and budget check, reports batch sizes that do not fit in GPU memory),
      `src/pipeline/status.py` (live `status.html`/`status.json`, `--watch`, `--serve`, time left), `src/pipeline/notify.py`
      (optional ntfy / Slack / Discord / Telegram messages, secrets from environment variables).

---

## Changes made to the original plan
- Added `configs/` as a single place for all parameters, and `scripts/` and `tests/` folders.
- Removed dummy checkpoints, the dummy config and the separate model-download script; only files
  that are used are created.
- Corruptions, attacks and poisoning are three sub-stages within Step 3, each with its own verification,
  so a problem in one does not block the others.
- BIM, MI-FGSM and both poisoning methods start with conservative default parameters kept in `configs/`.
- Verification scripts are written alongside each step instead of only at the end.

## Pending confirmations
None blocking. Parameters for BIM, MI-FGSM and the backdoor use the conservative defaults above and
can be changed in `configs/` at any time.
