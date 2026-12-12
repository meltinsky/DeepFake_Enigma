# DeepFake Enigma

A reproducible research framework for **binary deepfake detection** (RVF10K, 256x256 images, classes `fake` / `real`) that
studies how detectors behave under three independent kinds of perturbation, and how defenses change that:

| Category | What it is | Where it lives |
|---|---|---|
| Image corruptions | Degradations of image quality (noise, blur, JPEG, brightness, contrast, motion blur, occlusion). Not adversarial. | `Data/Corrupted_dat/` |
| White-box evasion attacks | Test-time perturbations computed with the model's gradients: FGSM, PGD, BIM (I-FGSM), MI-FGSM. | `Data/Adversarial_dat/` |
| Black-box evasion attacks | Query-only attacks: finite differences and NES (probability scores), boundary attack (labels only). | `Data/Blackbox_dat/` |
| Training-time poisoning | Modified training sets: label flipping, backdoor trigger. | `Data/Poisoned_dat/` |

Models: ResNet50 and ViT-B/16 (torchvision), both at the native 256x256 resolution. Seven experimental configurations
(all trained on ResNet50; ViT-B/16 as baseline for the transferability study):

| # | Configuration | Run name (convention) |
|---|---|---|
| 1 | Baseline | `resnet50`, `vit_b_16` |
| 2 | Label-flipping poisoned model | `resnet50_labelflip_10` |
| 3 | Backdoor-poisoned model | `resnet50_backdoor_5` |
| 4 | Adversarial training | `resnet50_advtrain` |
| 5 | Gaussian noise augmentation | `resnet50_gaussaug` |
| 6 | Data sanitization (poisoning detection + retraining) | `resnet50_sanitized_backdoor_5`, `resnet50_sanitized_labelflip_10` |
| 7 | AugMix | `resnet50_augmix` |

The original dataset in `Data/Raw_dat/rvf10k` is never modified, and the categories above are kept in separate folders.
All training and evaluation runs locally (CUDA, mixed precision, batch sizes chosen for a 6 GB GPU); nothing is
launched automatically.

Status and plan: [ROADMAP.md](ROADMAP.md). **Remaining tasks, open decisions and invariants: [docs/handoff.md](docs/handoff.md).**
What to run and check after each implementation step: `docs/step_N_checks.md` (Step 5: `docs/step_5_checks.md`).
Open decisions and things still to tune: [docs/open_questions.md](docs/open_questions.md).

## Setup

Pick the environment file of your machine (it installs the matching PyTorch build plus everything in `requirements.txt`):

```powershell
conda env create -f environment-gpu.yml     # NVIDIA GPU (RTX 3060, L40S): PyTorch + CUDA 12.8
conda env create -f environment-mac.yml     # Mac with Apple silicon: PyTorch with Metal (MPS)
conda env create -f environment-cpu.yml     # no GPU (smoke tests only)
conda activate deepfake-enigma-gpu          # or deepfake-enigma-mac / deepfake-enigma-cpu
```

In an existing environment (for example `AML_project`) only `pip install -r requirements.txt` is needed; torch and torchvision must
already be installed. To update an existing environment to the files here: `conda env update -f environment-gpu.yml --prune`.
Check the installation with `python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"`
and the hardware profile with `python -c "from src.utils.hardware import get_profile; print(get_profile()['name'])"`.

All commands run from the project root as modules (`python -m src...`). Parameters live in `configs/`; command-line flags
override them (precedence: flag > YAML > built-in default).

## Layout

```text
configs/            models.yaml, attacks.yaml, corruptions.yaml, poisoning.yaml, hardware.yaml, pipeline.yaml, training/<model>.yaml
Data/
  Raw_dat/rvf10k/{train,valid}/{fake,real}     original dataset (read-only)
  Splits/valid_test_split.json                 which raw valid images form the 'valid' and the 'test' half
  Corrupted_dat/<Corruption>/<level>/<split>/<class>/   + metadata.csv per corruption
  Adversarial_dat/<Attack>/<model_tag>/<setting>/<split>/<class>/   + metadata.csv   (white-box)
  Blackbox_dat/<Attack>/<model_tag>/eps_E_255_q_Q/<split>/<class>/   + results.csv   (black-box, cached)
  Poisoned_dat/{Label_Flipping,Backdoor}/rate_N/train/...   + Backdoor/triggered_valid
  Sanitized_dat/{Label_Flipping,Backdoor}/rate_N/   suspects.csv + summary.json (nothing is copied or deleted)
Models/<run>/       best.pth, last.pth, config.yaml
results/
  training/<run>/experiment_NNN/   history.csv, metrics.json, config.yaml, plots/
  evaluation/<model_tag>/          clean.json, robustness.csv, blackbox.csv, backdoor.csv, efficiency.json, predictions.csv.gz, timings.csv
  evaluation/report/               tables, plots and report.md across all models
  smoke/<model_tag>/               output of --smoke runs (never mixed with real results)
  pipeline/                        state.json, pipeline.log, timings.csv, summary.csv, logs/<step>.log of the overnight pipeline
src/
  utils/        paths, config, seeds, image I/O, metadata, hardware profiles, timing log (shared by every pipeline)
  data/         splits.py (valid/test), preprocessing and DataLoaders (class mapping fake=0, real=1)
  models/       ResNet50 / ViT-B/16 builders (ViT with interpolated position embeddings), checkpoint loading
  training/     train.py (CLI), trainer.py, metrics.py, experiment.py
  corruptions/  methods.py and generate_corruptions.py
  attacks/      attack_methods.py, engine.py, generate_{fgsm,pgd,bim,mi_fgsm}.py, blackbox.py, run_blackbox.py
  poisoning/    generate_poisoned.py
  defenses/     gaussian_augmentation.py, adversarial_training.py, augmix.py, sanitize.py
  evaluation/   evaluate.py, efficiency.py, report.py, analysis.py, significance.py, verify_{training,datasets,poisoning}.py
  pipeline/     run_all.py (the overnight pipeline), estimate.py (time estimate), status.py (live status), notify.py
scripts/        download_dataset.py
tests/          test_attack_methods.py (white-box and black-box)
docs/           per-step checklists and open questions
```

```mermaid
flowchart LR
  RAW[Raw_dat] --> SPLIT[valid / test split]
  RAW --> TRAIN[training]
  RAW --> COR[corruptions]
  TRAIN -->|Models/| ATK[white-box attacks]
  SPLIT --> ATK
  SPLIT --> COR
  RAW --> POI[poisoning]
  POI -->|--train-root| TRAIN
  POI --> SAN[sanitization]
  SAN -->|--exclude-list| TRAIN
  COR --> EVAL[evaluate]
  ATK --> EVAL
  TRAIN -->|Models/| BB[black-box attacks]
  BB --> EVAL
  POI -->|triggered_valid| EVAL
  TRAIN -->|Models/| EVAL
  EVAL --> REP[report]
```

## Workflow

Each stage has a verification command; the matching checklist in `docs/` lists what output to expect. Every command runs
on your own machine (Windows PowerShell, Conda env `AML_project`); training and evaluation are never started for you.

```powershell
# 0. Data, a fingerprint of the raw dataset, and the valid/test split (run these BEFORE generating or training anything)
python -m scripts.download_dataset
python -m src.evaluation.verify_datasets --raw-manifest write
python -m src.data.splits                       # halves of the raw valid folder -> Data/Splits/valid_test_split.json

# 1. Baselines (configuration 1). Defaults in configs/training/<model>.yaml: 256x256, mixed precision, batch 32 / 16 (ViT)
python -m src.evaluation.verify_training --model resnet50 --limit 4          # smoke test, writes to a temp folder
python -m src.evaluation.verify_training --model vit_b_16 --limit 4
python -m src.training.train --model resnet50
python -m src.training.train --model vit_b_16

# 2. Poisoned training sets and the poisoned models (configurations 2 and 3)
python -m src.poisoning.generate_poisoned --method label_flipping --rates 10
python -m src.poisoning.generate_poisoned --method backdoor --rates 5      # also builds Backdoor/triggered_valid (the backdoor test images)
python -m src.evaluation.verify_poisoning --expect-full
python -m src.training.train --model resnet50 --run-name resnet50_labelflip_10 --train-root Data/Poisoned_dat/Label_Flipping/rate_10
python -m src.training.train --model resnet50 --run-name resnet50_backdoor_5 --train-root Data/Poisoned_dat/Backdoor/rate_5 --horizontal-flip 0 --color-jitter 0

# 3. Training-time defenses (configurations 4, 5 and 7)
python -m src.training.train --model resnet50 --run-name resnet50_advtrain --adversarial-training
python -m src.training.train --model resnet50 --run-name resnet50_gaussaug --gaussian-augmentation
python -m src.training.train --model resnet50 --run-name resnet50_augmix --augmix

# 4. Data sanitization (configuration 6): detect the poisoned images, then retrain without them
#    backdoor: activation clustering on the BACKDOORED model's activations (same rate as the backdoor model)
python -m src.defenses.sanitize --method backdoor --rate 5 --model resnet50 --checkpoint Models/resnet50_backdoor_5/best.pth --model-tag resnet50_backdoor_5
python -m src.training.train --model resnet50 --run-name resnet50_sanitized_backdoor_5 --train-root Data/Poisoned_dat/Backdoor/rate_5 --exclude-list Data/Sanitized_dat/Backdoor/rate_5/suspects.csv --horizontal-flip 0 --color-jitter 0
#    label flipping: out-of-fold label-noise detection on frozen ImageNet features
python -m src.defenses.sanitize --method label_flipping --rate 10 --model resnet50
python -m src.training.train --model resnet50 --run-name resnet50_sanitized_labelflip_10 --train-root Data/Poisoned_dat/Label_Flipping/rate_10 --exclude-list Data/Sanitized_dat/Label_Flipping/rate_10/suspects.csv

# 5. Corruptions (all 7 types and levels) for every split, and verification
python -m src.corruptions.generate_corruptions --corruption all --splits train valid test
python -m src.evaluation.verify_datasets --expect-full --check-reproducible 3

# 6. White-box attacks on the test split, per baseline model (same four commands for both architectures = transferability)
foreach ($m in "resnet50", "vit_b_16") {
    foreach ($a in "fgsm", "pgd", "bim", "mi_fgsm") { python -m "src.attacks.generate_$a" --model $m --splits test }
}

# 7. Evaluate every model (clean, 7 corruptions, 4 white-box + transfer, 3 black-box, backdoor ASR, size and speed)
python -m src.evaluation.evaluate --model vit_b_16
foreach ($run in "resnet50", "resnet50_labelflip_10", "resnet50_backdoor_5", "resnet50_advtrain", "resnet50_gaussaug", "resnet50_augmix", "resnet50_sanitized_backdoor_5", "resnet50_sanitized_labelflip_10") {
    python -m src.evaluation.evaluate --model resnet50 --checkpoint "Models/$run/best.pth" --model-tag $run
}
python -m src.evaluation.report                  # results/evaluation/report/report.md, CSV tables and plots

# Integrity checks at any time
python -m src.evaluation.verify_datasets --raw-manifest check
python -m tests.test_attack_methods
```

Quick checks before the expensive runs (all write somewhere separate from the real results):

```powershell
python -m src.evaluation.evaluate --model resnet50 --smoke      # 8 images/class, black-box on 4 images x 100 queries
python -m src.attacks.run_blackbox --model resnet50 --smoke     # only the black-box attacks
python -m src.defenses.sanitize --method backdoor --rate 5 --model resnet50 --checkpoint Models/resnet50_backdoor_5/best.pth --model-tag resnet50_backdoor_5 --limit 200 --output-dir results/smoke/sanitize
python -m src.training.train --model resnet50 --model-dir results/smoke/models --results-dir results/smoke/training --limit 8 --epochs 1
```

Every generator accepts `--limit N` and `--output-root <dir>` to be tried on a few images without touching existing data.
If the GPU runs out of memory lower `--batch-size` (training, evaluation and attacks all accept it) or `--query-batch-size`
(black-box). The black-box budget (epsilon 8/255, 1000 queries per image, 100 test images, per-attack parameters) is in
`configs/attacks.yaml` under `blackbox:` and can be overridden with `--epsilon`, `--max-queries`, `--n-images`.

### Everything in one command (overnight)

```powershell
python -m src.pipeline.run_all              # data, verification, training, sanitization, attacks, evaluation, report
python -m src.pipeline.run_all --list       # what is done / pending / failed, runs nothing
```

The pipeline (`src/pipeline/run_all.py`, parameters in `configs/pipeline.yaml`) is chosen per architecture with `--models`:
`resnet` (default: the first run), `vit`, or `all`. For ResNet50 it trains the baseline and the other configurations (every poisoned and
sanitized configuration once per poison rate: label flipping 5/10/20/30 %, backdoor 1/5/10 %, i.e. 18 models), generates every
corruption for `train`, `valid` and `test` (Gaussian noise levels 1, 2, 4, 8, 16, 32), the white-box attacks for the baseline,
evaluates all models (black-box included) and writes the report. For the ViT-B/16 it trains the baseline by default (add
configuration names under `architectures.vit_b_16` in the config to train the defenses on it too). Suggested order:
`run_all` (ResNet50), then `run_all --models vit`, then `run_all --models all`: finished steps are skipped and the ResNet
evaluations are repeated once to add the ResNet <-> ViT transfer results (they notice that new adversarial datasets exist).
Reduce the rate lists in the config if 18 models do not fit into your time.

- **Crash-proof.** Every step is its own process. A failing step is tried again up to 3 times (a training attempt resumes from
  its last saved epoch); if it still fails the pipeline stops. Verification steps (smoke test, unit tests, `verify_*`) are
  only reported. After a crash, reboot or Ctrl+C run **the same command again**: finished steps are skipped and an unfinished
  training continues from its last checkpoint; dataset generation and black-box attacks continue from their caches.
- **Training stops by itself.** Each model trains until its validation metrics plateau or until its time limit (1 h per model,
  2 h for the baseline), always at the last saved checkpoint. The plateau rule is lenient (`train.early_stopping` in
  `configs/training/*.yaml`): 6 epochs in a row without a gain of 0.1 % validation accuracy or a 0.5 % drop of the
  validation loss, and never before 8 epochs **and** 20 minutes of training. The time limit counts the total training time of
  a model, summed over resumed sessions.
- **Continue a model later.** `python -m src.pipeline.run_all --extend-hours 1` gives every model that ended on the time limit one
  more hour (they resume from `last.pth`; their evaluation is repeated). For one model:
  `python -m src.training.train --model resnet50 --run-name resnet50_advtrain --resume --time-limit-hours 2` (the limit is the
  new TOTAL). Extend the baseline before the attacks are generated, because the attack datasets belong to one checkpoint.
- **Logs.** `results/pipeline/`: `pipeline.log` (events), `timings.csv` (seconds per step and attempt), `logs/<step>.log`
  (complete output of each step), `summary.csv`, `state.json`. Per model: `results/training/<run>/experiment_*/history.csv`
  (loss, accuracy, learning rate, seconds per epoch / train / validation, cumulative seconds) and `Models/<run>/training_state.json`
  (status, stop reason, total seconds); `results/evaluation/<tag>/timings.csv` (seconds per clean evaluation, corruption, attack
  setting, black-box attack, backdoor, efficiency). Corruption and attack generation steps are timed in `timings.csv` too
  (one step per corruption and per attack).
- Other options: `--only REGEX`, `--force REGEX`, `--profile NAME`, `--download`, `--no-keep-awake` (by default the pipeline asks
  Windows/macOS not to sleep while it runs).
- **Will it fit into the night?** `python -m src.pipeline.run_all --budget-hours 10` (or `python -m src.pipeline.estimate`) first
  measures this machine for a few minutes: training step and data-loader speed at the profile's batch size (a batch that does not
  fit into GPU memory is reported instead of crashing at night), inference and gradient throughput, black-box latency, and each
  corruption on a few real images. It prints the time per phase as `low / expected / high` (training is a range because it ends
  on a plateau or the time limit), the expected finish time, and whether the plan fits the budget (`--strict-budget` refuses to
  start if it does not). The result is saved in `results/pipeline/estimate.json`.
- **Live status.** While the pipeline runs, `results/pipeline/status.html` (open it in a browser, it reloads itself every 20 s)
  shows the current step and attempt, steps done / pending / failed, the training progress of every model (epoch, validation
  accuracy, hours used of its limit), the time left (from the estimate) and the tail of the current log. From another terminal:
  `python -m src.pipeline.status` (once), `--watch` (every 10 s) or `--serve` (page at `http://127.0.0.1:8000/status.html`; with
  `--host 0.0.0.0` it is reachable from your phone on the same network, without a password).
- **Notifications (optional).** Set `notifications.provider` in `configs/pipeline.yaml` to `ntfy`, `slack`, `discord` or `telegram`
  and put the URL / token in an environment variable (for example `$env:PIPELINE_WEBHOOK_URL = "https://ntfy.sh/my-private-topic"`).
  You get a message when a step fails for good, when the pipeline stops, finishes or is interrupted (and, if enabled, when each model
  finishes training). Nothing is sent by default.

### Hardware profiles

Batch sizes, data-loader workers and mixed precision come from `configs/hardware.yaml`. The profile is detected automatically
(CUDA memory, Apple GPU, or CPU) and can be forced with `--profile <name>` on any command or the environment variable
`DEEPFAKE_PROFILE`. Explicit flags (`--batch-size`, ...) always win.

| Profile | Machine | Device | ResNet50 / ViT train batch | Mixed precision | Workers |
|---|---|---|---|---|---|
| `rtx3060_6gb` | RTX 3060 Laptop, 6 GB | CUDA | 32 / 16 | fp16 | 4 |
| `cuda_mid` | any CUDA GPU with 10-40 GB | CUDA | 64 / 32 | fp16 | 8 |
| `l40s_48gb` | NVIDIA L40S 48 GB, 24 cores, 64 GB RAM | CUDA | 128 / 64 | bf16 | 16 |
| `apple_silicon` (alias `mac_pro`) | Mac with Apple silicon (Metal / MPS), 32 GB+ | MPS | 32 / 16 | off | 6 |
| `cpu` | no GPU (smoke tests only) | CPU | 8 / 4 | off | 4 |

With a larger batch than the reference in `configs/training/<model>.yaml` the learning rate is scaled by sqrt(batch / reference)
(`lr_scaling` in the profile). Adversarial training uses smaller batches because its PGD step needs extra memory. On a Mac the
PyTorch CPU fallback for operators missing in Metal is enabled automatically; if the Mac is an Intel Mac Pro without Apple
silicon there is no usable GPU backend and the `cpu` profile is chosen (very slow). Examples:

```powershell
python -m src.pipeline.run_all --profile l40s_48gb
python -m src.training.train --model resnet50 --profile apple_silicon
```

### What makes it fast

- Corruption generation runs in several processes (`--workers`, the pipeline uses the profile's worker count); the files are identical
  for any number of workers because every image/corruption/level has its own seed.
- PNGs are written with compression level 1 (lossless, several times faster to encode; used by every generator).
- Evaluation predicts the images of all corruptions and attacks in ONE data-loader pass (workers start once, prefetch 4 batches).
- Training data-loader workers stay alive between epochs (`persistent_workers`), with read-ahead.
- On CUDA the three black-box attacks run in parallel threads (`parallel_blackbox` in the profile): they send tiny batches and
  mostly wait for the GPU, so they overlap well.
- Generated datasets, black-box results and evaluations are cached, so reruns only do the missing work.
- Mixed precision, large batches and many workers come from the hardware profile.
- Training: loss and accuracy are accumulated on the GPU (no host synchronization per batch), CUDA profiles use cuDNN autotuning and the
  channels-last layout for ResNet50 (`cudnn_benchmark`, `channels_last`: same model and accuracy, but training is then not bit-reproducible
  on those profiles), and with bf16 (L40S) the PGD step of adversarial training also runs in bf16.
- The validation loader uses half of the workers; the pipeline status page lists adversarial datasets with a depth-2 glob instead of
  walking every image file.
Not done on purpose, because they change numbers or reproducibility: fp16/bf16 inference in the evaluation and the white-box
attacks, `cudnn.benchmark`, `torch.compile`. They could give roughly 1.5-2x on the L40S if you accept tiny numerical differences.

### What the new pieces do

- **valid/test split.** `python -m src.data.splits` splits the raw `valid` folder, per class and with a fixed seed, into a `valid`
  half (checkpoint selection) and a `test` half (every reported number). It only writes a manifest; no image is copied. Test
  images keep the path `test/<class>/<name>` in generated datasets and metadata.
- **Black-box attacks** (`src/attacks/blackbox.py`). The attacker only talks to a query-counting oracle: `ScoreOracle` returns
  class probabilities (finite differences, NES), `LabelOracle` returns the predicted label only (boundary attack). Finite
  differences probes blocks of a 16x16x3 coordinate grid; NES uses antithetic sampling on a 64x64 noise grid; the boundary
  attack starts from an other-class image (or noise), binary-searches onto the decision boundary and then shrinks the L2
  distance. Per image the results record queries used, queries until success, success, L-infinity and L2 size, and time.
  Success is judged on the saved 8-bit PNG; FD and NES keep the L-infinity budget, the boundary attack does not (the report
  gives `attack_success_rate` and `attack_success_rate_within_eps`).
- **Data sanitization** (`src/defenses/sanitize.py`). Label flipping: out-of-fold logistic regression on frozen ImageNet
  features with a confident-learning rule. Backdoor: activation clustering (PCA + 2-means per class on the backdoored model's
  penultimate activations; the smaller well-separated cluster is flagged). Precision and recall against the poisoning
  metadata are reported (only for evaluating the defense). The suspects are a CSV list; `--exclude-list` makes training skip them.
- **AugMix** (`src/defenses/augmix.py`) uses `torchvision.transforms.AugMix` without the colour operations that would
  overlap with the brightness/contrast test corruptions; the Jensen-Shannon consistency loss is not used.
- **Per-image predictions and statistics.** Every evaluation saves `results/evaluation/<tag>/predictions.csv.gz`: for each image and
  setting (clean, each corruption level, each white-box setting and source model) the probability of `real` for the clean and the
  perturbed image, so any metric can be recomputed without evaluating again. `report` uses it for 95 % bootstrap confidence
  intervals (accuracy, ROC-AUC, attack success rate; images are resampled with replacement, `--bootstrap N`, default 2000) and for
  paired comparisons of every model with the baseline of its architecture on the same images: accuracy difference with an interval,
  exact McNemar p-value, Holm-adjusted over all settings of the model. Outputs: `confidence_intervals.csv`,
  `significance_vs_baseline.csv`, `clean_accuracy_ci.png` and a "Statistical analysis" section in `report.md`. Models evaluated
  before this feature have no predictions file and are skipped (evaluate them again).
- **Efficiency.** `efficiency.json` holds parameters, checkpoint size, inference time per image (fp32 and fp16), single-image
  latency, peak GPU memory and GFLOPs. `report` adds training seconds per epoch and the overhead of every model against the
  baseline of its architecture (training overhead for sanitization includes the detection time).

## Design rules

- **Separation:** training reads `train/` only (a poisoned or other set can be chosen with `--train-root`); validation always
  uses the clean raw `valid` half with no augmentation; the `test` half is used only for reported results; corrupted,
  adversarial, black-box and poisoned data never share a folder.
- **Reproducibility:** one global seed per pipeline (`configs/`); every generated image has a seed derived from the global
  seed, its path and its setting, so reruns give identical files. Training seeds Python/NumPy/PyTorch and the DataLoader.
  Each experiment stores its resolved config, seed and device.
- **Metadata:** every generated image is a row in its folder's `metadata.csv` (source, class, method, parameters, seed,
  size, status, ...); one shared schema for all generators.
- **No silent overwrites:** unchanged settings are skipped; changed settings, another seed or another checkpoint are
  refused unless `--overwrite`; each setting has its own folder; training refuses to replace existing checkpoints.
- **One preprocessing:** training, attacks and evaluation resize and normalize identically (checked by `verify_training`).
- **Single logit:** models output one logit (sigmoid / BCE); attack code wraps it as `[0, z]`, which gives identical loss
  and gradients. Label 1 = `real` is the positive class.

## Known limitations

- Test = half of the original RVF10K `valid` folder (the dataset has no test split of its own); the other half selects
  checkpoints. Models and generated data made before the split existed (224x224 era) must be regenerated.
- Adversarial datasets are stored as 8-bit PNG, so epsilons are whole numbers of 1/255.
- Black-box attacks use few queries (default 1000 per image) and only the first 100 test images; the finite-differences
  attack works on a coarse 16x16x3 grid. Success rates depend on this budget and are not comparable with white-box rates.
- Sanitization thresholds (silhouette, cluster size) are untuned starting values; inspect `summary.json` of each run.
- AugMix is used without the Jensen-Shannon consistency loss.
- Resuming training restores model, optimizer, scheduler and history but not the exact random state.
- ViT learning rate and the defense settings are untuned starting values (see `docs/open_questions.md`).
- None of the new code has been run on real data yet: see `docs/step_5_checks.md`.
