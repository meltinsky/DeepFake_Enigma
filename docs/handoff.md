# Handoff: state of the project and what is left

Read this first if you are picking the project up without the earlier conversation. Then read `README.md`
(layout and commands) and `ROADMAP.md` (plan, decisions, the final review).

## 1. State

All planned work is implemented (training, corruptions, FGSM/PGD/BIM/MI-FGSM, label-flipping and backdoor poisoning,
Gaussian augmentation and adversarial training, evaluation, transferability, report). The optional attacks DeepFool,
Carlini & Wagner and Square Attack were declined and are NOT planned.

Steps 1 to 5 were first written without torch, OpenCV, scikit-learn or the dataset, and were later run by the user on
another computer (assumed working). **Step 6 (see `ROADMAP.md`, checklist `docs/step_5_checks.md`) was written the same way
and has NOT been run**: 256x256 inputs, valid/test split, black-box attacks (finite differences, NES, boundary), data
sanitization, AugMix, the extended evaluation (ASR, confusion matrices, size/time/FLOPs) and report. Only the valid/test
split logic was tested (synthetic data).

What Step 6 invalidated: 224x224 checkpoints and 224x224 adversarial datasets (retrain / regenerate at 256), the old
full-`valid` Gaussian dataset for `--expect-full` (regenerate with `--splits test`).

Also part of Step 6 (not run yet): hardware profiles (`configs/hardware.yaml`; detection, batch sizes, bf16 on the L40S, MPS on
Macs), training that stops on a plateau or a total time limit (`Models/<run>/training_state.json`), and the overnight pipeline
`python -m src.pipeline.run_all` (`configs/pipeline.yaml`, state in `results/pipeline/state.json`). Rules to keep: every device
choice goes through `src.utils.hardware.select_device`, mixed precision through `autocast_ctx`, no float64 on the device
(MPS), and each pipeline step must stay idempotent so that rerunning the command resumes it.

The development workspace has no `torch`, OpenCV, `scikit-learn` or the dataset, so what could be tested there was limited:

| Tested (synthetic data / fake results) | NOT run in the workspace |
|---|---|
| Gaussian, JPEG, brightness, contrast, occlusion generation, resume, reproducibility, JPEG-quality check | Everything that imports `torch`: training, attacks, black-box attacks, evaluation, `verify_training` |
| Poisoning generation and `verify_poisoning`; raw-dataset manifest; valid/test split logic | Gaussian blur and motion blur (OpenCV), `scikit-learn` metrics and the sanitization detectors |
| `report.py` tables, plots and `report.md` (before the Step 6 additions) | Real RVF10K data |
| Syntax of every file (byte-compile) | |

## 2. Remaining tasks, in order

- [ ] **Snapshot the raw data** (if not done) before generating anything: `python -m src.evaluation.verify_datasets --raw-manifest write`,
      then create the valid/test split: `python -m src.data.splits`.
- [ ] **Run `docs/step_5_checks.md`** (sections 2 to 7) and fix whatever fails. Expected weak spots: torchvision `AugMix` /
      ViT weights on your torchvision version, GPU memory at 256x256, sanitization thresholds, black-box step sizes.
- [ ] **Train the models** that the report compares (run names are only a convention; the evaluation tag is chosen with
      `--model-tag`): `resnet50` and `vit_b_16` baselines, `resnet50_labelflip_10`, `resnet50_backdoor_5` (with
      `--horizontal-flip 0 --color-jitter 0`), `resnet50_advtrain`, `resnet50_gaussaug`, `resnet50_augmix`,
      `resnet50_sanitized_backdoor_5`, `resnet50_sanitized_labelflip_10`. Exact commands: README "Workflow".
- [ ] **Generate datasets** for each model that should appear in the transferability analysis (FGSM, PGD, BIM, MI-FGSM
      for ResNet50 and for ViT-B/16), all corruptions, label flipping and backdoor.
- [ ] **Evaluate every model**, then `python -m src.evaluation.report`; read `results/evaluation/report/report.md`.
- [ ] **Interpret and write the conclusions** (the report generates tables and figures, not conclusions).
- [ ] Optional cleanup once everything works: delete `checkpoints\`, `prompt.txt` (original spec, stale paths) and
      `metadata.csv.bak` files created by the first rewrite of old metadata.

### Decisions still open (none block the run)

- **ViT-B/16 learning rate / weight decay** (`configs/training/vit_b_16.yaml`, 5e-5 / 0.01) are untuned: tune after a first run.
- **Defense settings** are untuned starting values (`defense:` in `configs/training/*.yaml`): Gaussian sigmas 1/2/4/8 with
  p=0.5; adversarial training PGD epsilon 4/255, 5 iterations, 50 % of each batch (about 3.5x slower training).
- **Test split:** done in Step 6. The raw `valid` folder is split in two halves by `python -m src.data.splits`: `valid` selects
  checkpoints and drives the LR scheduler, `test` is used for every reported number. Create the manifest before generating
  or training anything; changing it (`--overwrite`) invalidates models and generated data.
- **Sanitization thresholds** (`--silhouette-threshold`, `--size-threshold`, label-noise rule) and the **black-box step sizes**
  (`configs/attacks.yaml`, `blackbox:`) are untuned starting values; see `docs/step_5_checks.md` sections 5 and 6.
- **BIM / MI-FGSM / backdoor parameters** are conservative defaults in `configs/attacks.yaml` and `configs/poisoning.yaml`;
  change them there (each setting gets its own folder, nothing is overwritten).
- Torch version: only `torch.amp.GradScaler` has a fallback; see `docs/open_questions.md`.

## 3. Invariants: do not break these

- Class mapping `fake=0`, `real=1`; models output ONE logit (sigmoid/BCE). `SingleLogitAdapter` wraps it as `[0, z]` for the
  attacks. Probability of class 1 = `sigmoid(z)`.
- `Data/Raw_dat/rvf10k` is read-only. Corrupted / adversarial / poisoned data live in separate folders. Training reads
  `train/` only (`data.train_root` / `--train-root` may point at a poisoned set); validation is always the clean raw `valid`
  split without augmentation.
- One preprocessing for training, attacks and evaluation (EXIF-corrected RGB, PIL resize, ImageNet normalization).
  `verify_training` checks this.
- Adversarial images are 8-bit PNG at the model input size (256x256, the native size, so no resizing), epsilons are whole
  numbers of 1/255. Corruptions are native 256x256 (PNG; JPEG_Compression writes real `.jpg`).
- Splits: `train`, `valid` and `test`; `valid` and `test` are the two halves of the raw `valid` folder (manifest in
  `Data/Splits`). A test image has the project path `test/<class>/<name>` but is read from `valid/` (`src.data.splits.source_path`);
  old metadata saying `valid/...` is mapped to its real half with `effective_split`. Training validates on `valid` only.
- Black-box attacks only reach the model through `ScoreOracle` (probabilities) or `LabelOracle` (labels), which count every
  query; results are cached per image by a signature (`CODE_VERSION` in `run_blackbox.py` must be bumped when an attack's
  behaviour changes). Their images live in `Data/Blackbox_dat`, outside the white-box auto-discovery.
- Sanitization never deletes or copies data: it writes `suspects.csv`; training skips the listed images (`data.exclude_list`).
  Run-name convention used by the report: `<arch>_sanitized_<method>_<rate>` pairs with `<arch>_<method>_<rate>`.
- Seeds: `stable_seed` in `src/utils/seed.py`. Gaussian corruption uses `bits=64` and `fmt_255(level)` in the seed text so
  the existing Gaussian dataset is reproduced exactly; changing the formula invalidates existing outputs.
- The attack engine's `config_signature` (in `src/attacks/engine.py`) decides whether existing FGSM/PGD images are "up to date";
  changing what goes into it makes everything regenerate.
- One metadata schema for all generators: `METADATA_FIELDS` in `src/utils/metadata.py` (extend it there only).
- No silent overwrites: skip unchanged settings, refuse changed ones without `--overwrite`; `--checkpoint` requires `--model-tag`;
  training refuses to replace existing checkpoints.
- Paths come from `src/utils/paths.py`; parameters from `configs/`. YAML floats need the `1.0e-4` form (`1e-4` parses as a string).

## 4. How to extend

- **New corruption:** function in `src/corruptions/methods.py`, entry in `CORRUPTIONS` (`generate_corruptions.py`), levels in
  `configs/corruptions.yaml`.
- **New attack:** function in `src/attacks/attack_methods.py` (input images in [0, 1]), a small `generate_<name>.py` using
  `run_generation` / `iterative_param_sets`, grid in `configs/attacks.yaml`, a check in `tests/test_attack_methods.py`.
- **New model:** builder in `src/models/`, branch in `create_model`, entries in `configs/models.yaml` and `configs/training/`.
- **New defense:** `src/defenses/`, hook it through `defense:` in the training config and `src/training/trainer.py`.
- **New poisoning method:** extend `src/poisoning/generate_poisoned.py` and `verify_poisoning.py`.

## 5. Working notes

- Run everything as modules from the project root (`python -m src....`); `src`, `scripts`, `tests` are namespace packages.
- Verification scripts: `verify_training` (smoke test, 14 checks), `verify_datasets` (corruptions and attacks, counts,
  reproducibility, raw-data manifest), `verify_poisoning`, `tests/test_attack_methods.py`. Run the matching one after any change.
- Interpretation of evaluation rows: `corruption`; `self` = adversarial examples from this exact checkpoint (white-box);
  `transfer` = examples from another checkpoint (transferability). Decided by checkpoint SHA-256.
- Windows PowerShell: avoid `\` line continuations and bash heredocs.
