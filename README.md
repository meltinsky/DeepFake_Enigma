# DeepFake Enigma

A reproducible research framework for **binary deepfake detection** (RVF10K, classes `fake` / `real`) that studies how
detectors behave under three independent kinds of perturbation, and how defenses change that:

| Category | What it is | Where it lives |
|---|---|---|
| Image corruptions | Degradations of image quality (noise, blur, JPEG, brightness, contrast, motion blur, occlusion). Not adversarial. | `Data/Corrupted_dat/` |
| Adversarial evasion attacks | Test-time perturbations computed against a model: FGSM, PGD, BIM, MI-FGSM. | `Data/Adversarial_dat/` |
| Training-time poisoning | Modified training sets: label flipping, backdoor trigger. | `Data/Poisoned_dat/` |

Models: ResNet50 and ViT-B/16 (torchvision). Defenses: Gaussian-noise augmentation and adversarial training.
The original dataset in `Data/Raw_dat/rvf10k` is never modified, and the three categories above are kept in separate folders.

Status and plan: [ROADMAP.md](ROADMAP.md). **Remaining tasks, open decisions and invariants: [docs/handoff.md](docs/handoff.md).**
What to run and check after each implementation step: `docs/step_N_checks.md`.
Open decisions and things still to tune: [docs/open_questions.md](docs/open_questions.md).

## Setup

```powershell
conda activate AML_project
pip install -r requirements.txt
```

All commands run from the project root as modules (`python -m src...`). Parameters live in `configs/`; command-line flags
override them (precedence: flag > YAML > built-in default).

## Layout

```text
configs/            models.yaml, attacks.yaml, corruptions.yaml, poisoning.yaml, training/<model>.yaml
Data/
  Raw_dat/rvf10k/{train,valid}/{fake,real}     original dataset (read-only)
  Corrupted_dat/<Corruption>/<level>/<split>/<class>/   + metadata.csv per corruption
  Adversarial_dat/<Attack>/<model_tag>/<setting>/<split>/<class>/   + metadata.csv
  Poisoned_dat/{Label_Flipping,Backdoor}/rate_N/train/...   + Backdoor/triggered_valid
Models/<run>/       best.pth, last.pth, config.yaml
results/
  training/<run>/experiment_NNN/   history.csv, metrics.json, config.yaml, plots/
  evaluation/<model_tag>/          clean.json, robustness.csv, backdoor.csv
  evaluation/report/               tables, plots and report.md across all models
src/
  utils/        paths, config, seeds, image I/O, metadata (shared by every pipeline)
  data/         preprocessing and DataLoaders (class mapping fake=0, real=1)
  models/       ResNet50 / ViT-B/16 builders, checkpoint loading
  training/     train.py (CLI), trainer.py, metrics.py, experiment.py
  corruptions/  methods.py and generate_corruptions.py
  attacks/      attack_methods.py, engine.py, generate_{fgsm,pgd,bim,mi_fgsm}.py
  poisoning/    generate_poisoned.py
  defenses/     gaussian_augmentation.py, adversarial_training.py
  evaluation/   evaluate.py, report.py, verify_{training,datasets,poisoning}.py
scripts/        download_dataset.py
tests/          test_attack_methods.py
docs/           per-step checklists and open questions
```

```mermaid
flowchart LR
  RAW[Raw_dat] --> TRAIN[training]
  RAW --> COR[corruptions]
  TRAIN -->|Models/| ATK[attacks]
  RAW --> ATK
  RAW --> POI[poisoning]
  POI -->|--train-root| TRAIN
  COR --> EVAL[evaluate]
  ATK --> EVAL
  POI -->|triggered_valid| EVAL
  TRAIN -->|Models/| EVAL
  EVAL --> REP[report]
```

## Workflow

Each stage has a verification command; the matching checklist in `docs/` lists what output to expect.

```powershell
# 0. Data, and a fingerprint of the raw dataset (run the manifest BEFORE generating anything)
python -m scripts.download_dataset
python -m src.evaluation.verify_datasets --raw-manifest write

# 1. Train the baselines (defaults in configs/training/<model>.yaml)
python -m src.evaluation.verify_training --model resnet50          # smoke test, writes to a temp folder
python -m src.training.train --model resnet50
python -m src.training.train --model vit_b_16

# 2. Corruptions (all types and levels) and verification
python -m src.corruptions.generate_corruptions --corruption all --splits valid
python -m src.evaluation.verify_datasets --expect-full --check-reproducible 3

# 3. Adversarial attacks, per model
python -m src.attacks.generate_fgsm --model resnet50 --splits valid
python -m src.attacks.generate_pgd --model resnet50 --splits valid
python -m src.attacks.generate_bim --model resnet50 --splits valid
python -m src.attacks.generate_mi_fgsm --model resnet50 --splits valid
#    same four commands with --model vit_b_16 for cross-model transferability

# 4. Poisoned training sets, and models trained on them (own folders via --run-name)
python -m src.poisoning.generate_poisoned --method label_flipping
python -m src.poisoning.generate_poisoned --method backdoor
python -m src.evaluation.verify_poisoning --expect-full
python -m src.training.train --model resnet50 --run-name resnet50_labelflip_10 --train-root Data/Poisoned_dat/Label_Flipping/rate_10
python -m src.training.train --model resnet50 --run-name resnet50_backdoor_5 --train-root Data/Poisoned_dat/Backdoor/rate_5 --horizontal-flip 0 --color-jitter 0

# 5. Defenses
python -m src.training.train --model resnet50 --run-name resnet50_gaussaug --gaussian-augmentation
python -m src.training.train --model resnet50 --run-name resnet50_advtrain --adversarial-training

# 6. Evaluate every model, then aggregate
python -m src.evaluation.evaluate --model resnet50
python -m src.evaluation.evaluate --model vit_b_16
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models/resnet50_gaussaug/best.pth --model-tag resnet50_gaussaug
python -m src.evaluation.report                                    # results/evaluation/report/report.md

# Integrity checks at any time
python -m src.evaluation.verify_datasets --raw-manifest check
python -m tests.test_attack_methods
```

Every generator accepts `--limit N` and `--output-root <dir>` to be tried on a few images without touching existing data.

## Design rules

- **Separation:** training reads `train/` only (a poisoned or other set can be chosen with `--train-root`); validation always
  uses the clean raw `valid` split with no augmentation; corrupted, adversarial and poisoned data never share a folder.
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

- There is no test split: the RVF10K `valid` split is used for model selection and for every reported number.
- Adversarial datasets are stored as 8-bit PNG, so epsilons are whole numbers of 1/255.
- Resuming training restores model, optimizer, scheduler and history but not the exact random state.
- ViT learning rate and the defense settings are untuned starting values (see `docs/open_questions.md`).
