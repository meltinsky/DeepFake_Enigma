# Step 4 checks: defenses, evaluation, transferability

Run in order, from the project root, in `AML_project`. Steps 1 to 3 must have passed first.

## What was tested here, and what was not

- Tested on fake results: `report.py` (tables and plots for two models; the plots were checked by eye).
- Not tested (needs torch, scikit-learn and the data): both defenses, `evaluate.py`, and the new
  `verify_training` checks. Everything below is the first real run.

## 1. Defense checks inside the training smoke test

```powershell
python -m src.evaluation.verify_training --model resnet50
python -m src.evaluation.verify_training --model vit_b_16 --limit 4
```

Expected: 14 `[PASS]` lines (three new ones):

- `Defense: Gaussian augmentation`: noise std is about sigma, applied to training transforms only.
- `Defense: adversarial training batch`: half of a batch is attacked, change at most 4/255 per pixel, the rest of
  the batch is untouched and the model is back in training mode.
- `Defense: training with both defenses`: one epoch runs with both enabled.

## 2. Train the defended models (each in its own folder; the baseline is not touched)

A quick try first:

```powershell
python -m src.training.train --model resnet50 --run-name try_gaussaug --gaussian-augmentation --limit 8 --epochs 1 --no-pretrained
python -m src.training.train --model resnet50 --run-name try_advtrain --adversarial-training --limit 8 --epochs 1 --no-pretrained
```

Then the real runs (add the same flags for `--model vit_b_16`):

```powershell
python -m src.training.train --model resnet50 --run-name resnet50_gaussaug --gaussian-augmentation
python -m src.training.train --model resnet50 --run-name resnet50_advtrain  --adversarial-training
python -m src.training.train --model resnet50 --run-name resnet50_labelflip_10 --train-root Data\Poisoned_dat\Label_Flipping\rate_10
python -m src.training.train --model resnet50 --run-name resnet50_backdoor_5   --train-root Data\Poisoned_dat\Backdoor\rate_5 --horizontal-flip 0 --color-jitter 0
```

Settings: `defense:` section of `configs\training\<model>.yaml` (Gaussian sigmas 1, 2, 4, 8 with probability 0.5;
adversarial training PGD epsilon 4/255, 5 iterations, 50 % of each batch).

Things to know:

- Adversarial training is much slower: a step costs about `1 + iterations * adv_ratio` times a normal one
  (3.5x with the defaults). Lower `iterations` or `adv_ratio` in the config if it is too slow.
- In adversarial training the reported train accuracy includes adversarial examples, so it is lower than the clean
  train accuracy; validation is always clean.
- Backdoor sets are trained with `--horizontal-flip 0 --color-jitter 0`: a flip moves the fixed trigger to the other
  corner and jitter changes its colour, which would dilute the attack.
- The ViT has no baseline yet unless you ran Step 2, section 5 for it (`python -m src.training.train --model vit_b_16`);
  its learning rate is untuned (see `docs\open_questions.md`).

## 3. Adversarial datasets from the second model (needed for transferability)

```powershell
python -m src.attacks.generate_fgsm --model vit_b_16 --splits valid
python -m src.attacks.generate_pgd --model vit_b_16 --splits valid
python -m src.attacks.generate_bim --model vit_b_16 --splits valid
python -m src.attacks.generate_mi_fgsm --model vit_b_16 --splits valid
```

They go to `Data\Adversarial_dat\<attack>\vit_b_16\`. To attack a defended model directly (white-box), add
`--checkpoint Models\resnet50_advtrain\best.pth --model-tag resnet50_advtrain` to a generator with `--model resnet50`.

## 4. Evaluate every model

One command per model; each one evaluates all generated datasets that exist at that moment (re-run it after
generating more):

```powershell
python -m src.evaluation.evaluate --model resnet50
python -m src.evaluation.evaluate --model vit_b_16
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models\resnet50_gaussaug\best.pth --model-tag resnet50_gaussaug
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models\resnet50_advtrain\best.pth --model-tag resnet50_advtrain
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models\resnet50_labelflip_10\best.pth --model-tag resnet50_labelflip_10
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models\resnet50_backdoor_5\best.pth --model-tag resnet50_backdoor_5
```

Each writes `results\evaluation\<model_tag>\clean.json`, `robustness.csv` and (when
`Data\Poisoned_dat\Backdoor\triggered_valid` exists) `backdoor.csv`.

Expected for the baseline: the printed clean accuracy equals your known validation accuracy; corruption and
adversarial accuracy drop as the level grows; rows labelled `self` are much lower than rows labelled `transfer`
for adversarial datasets; the backdoor attack success rate of an unpoisoned model is close to its `clean` baseline,
and much higher for `resnet50_backdoor_*`.

Use `--skip-robustness` / `--skip-backdoor` for a quick clean-only run.

## 5. Report

```powershell
python -m src.evaluation.report
```

Writes to `results\evaluation\report\`: `clean_summary.csv`, `robustness_all.csv`, `corruption_table.csv`,
`adversarial_table.csv`, `backdoor_summary.csv`, `summary_table.csv` and the plots `corruption_accuracy.png`,
`adversarial_accuracy.png`, `transferability_<attack>.png`, `backdoor_asr.png`, `summary.png`.

Check that the rows and columns cover every model and dataset you expect (a missing cell means that pair was not
evaluated, for example because the dataset did not exist when that model was evaluated).

## What could need fixing

| Symptom | Likely cause |
|---|---|
| `evaluate` fails to load a checkpoint | Wrong `--model` for that checkpoint, or head settings differ (`--num-classes`, `--head-dropout`). Defended ResNet50 models use the same head as the baseline. |
| Everything is labelled `transfer` and nothing `self` | The checkpoint file differs from the one used to generate the adversarial datasets (different SHA-256). Expected for defended models. |
| `evaluate` reports unknown format for a metadata file | An old `metadata.csv` from before Step 1; delete it only if it can be regenerated, or report it. |
| Evaluation is slow | It runs the model on every generated image (about 30 datasets of 3 000 images); use `--roots` to evaluate only some folders. |
| Backdoor ASR of the baseline is high | The clean baseline column shows how often clean non-target images are already predicted as the target class; compare against it. |
| `report` shows empty cells | That model was evaluated before the dataset existed; run `evaluate` for it again. |

## What to report back

- Any traceback and the check that failed.
- Whether defended models changed the clean accuracy noticeably (they usually trade some clean accuracy for robustness).
- Whether the report tables and plots look complete.
