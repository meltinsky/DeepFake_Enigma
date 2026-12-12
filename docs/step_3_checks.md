# Step 3 checks: corruptions, BIM / MI-FGSM, poisoning

Run in order, from the project root, in `AML_project`.

## What was already tested here, and what was not

Tested during development on a tiny synthetic dataset (32 images, not RVF10K):

- Corruptions: Gaussian, JPEG, brightness, contrast and occlusion generation, resume (second run skips everything),
  reproducibility check, JPEG quantization check, noise scaling (std of the difference matches sigma), expected counts.
- Raw-dataset manifest (`write` and `check`).
- Label flipping and backdoor generation, skip of unchanged folders, refusal of changed settings, name collisions
  (the same file name in both classes), nesting across rates, and `verify_poisoning`.

NOT tested at all (no OpenCV or torch in the development environment), so look at these first:

- Gaussian blur and motion blur (need OpenCV, `cv2`).
- BIM and MI-FGSM attacks and their generators (need torch and the model).
- Training on a poisoned set (`--train-root`).

## 0. Before generating anything: snapshot the raw dataset

```powershell
python -m src.evaluation.verify_datasets --raw-manifest write
```

Writes `results\raw_manifest.json` (SHA-256 of every raw file). Re-run with `check` at the end of the step.

## 1. Corruptions

```powershell
# Quick try on a few images, outside Data/
python -m src.corruptions.generate_corruptions --corruption all --splits valid --limit 4 --output-root $env:TEMP\corr_check
python -m src.evaluation.verify_datasets --roots (Get-ChildItem $env:TEMP\corr_check -Directory).FullName

# Real generation (valid split), then verification
python -m src.corruptions.generate_corruptions --corruption all --splits valid
python -m src.evaluation.verify_datasets --expect-full --check-reproducible 3
python -m src.evaluation.verify_datasets --raw-manifest check
```

Optional: `--splits train valid` or `--corruption gaussian jpeg` for a subset.

Expected:

- The generator ends each corruption/level with `errors: 0`.
- The existing Gaussian folders are recognized: `generated: 0 | skipped: N` for sigma 1, 2, 4 and 8. The first run
  rewrites `Data\Corrupted_dat\Gaussian\metadata.csv` with new columns and keeps one `metadata.csv.bak`.
  If it regenerates instead, report it (the seeds or settings no longer match the existing images).
- `verify_datasets` prints `RESULT: OK` for every folder; Gaussian `std d` is close to sigma (about 1, 2, 4, 8).
- `reproducibility: ... regenerated images compared with the existing files` followed by `RESULT: OK`.
- `Raw dataset: ... UNCHANGED`.

Look at the images once (blur and motion blur are untested):

```powershell
Invoke-Item (Get-ChildItem Data\Corrupted_dat\Motion_Blur\kernel_15\valid\fake -File | Select-Object -First 1).FullName
Invoke-Item (Get-ChildItem Data\Corrupted_dat\Gaussian_Blur\kernel_7\valid\fake -File | Select-Object -First 1).FullName
Invoke-Item (Get-ChildItem Data\Corrupted_dat\Occlusion\area_20\valid\fake -File | Select-Object -First 1).FullName
```

Things that may need fixing:

| Symptom | Likely cause |
|---|---|
| `ModuleNotFoundError: cv2` | Install `opencv-python` (already in `requirements.txt`). |
| Blur images look wrong or identical to the originals | OpenCV version difference; report it. |
| `pixels differ from the regenerated image` in the reproducibility check | Different library versions than the ones that wrote the files, or the files were generated with another seed (`--generation-seed`). |
| Count mismatch with `--expect-full` | The corruption was generated with `--limit` or only for one split. |

## 2. BIM and MI-FGSM

```powershell
python -m tests.test_attack_methods
python -m src.attacks.generate_bim --model resnet50 --splits valid --limit 4 --output-root $env:TEMP\bim_check
python -m src.attacks.generate_mi_fgsm --model resnet50 --splits valid --limit 4 --output-root $env:TEMP\mifgsm_check
python -m src.evaluation.verify_datasets --roots $env:TEMP\bim_check $env:TEMP\mifgsm_check
```

Expected: `ALL TESTS PASSED` (it now also checks BIM, MI-FGSM, determinism and that MI-FGSM with decay 0 equals BIM);
`errors: 0`; `bound violations=0`; adversarial accuracy below clean accuracy in the generator output.

Then the full runs (written to `Data\Adversarial_dat\BIM\resnet50` and `...\MI_FGSM\resnet50`):

```powershell
python -m src.attacks.generate_bim --model resnet50 --splits valid
python -m src.attacks.generate_mi_fgsm --model resnet50 --splits valid
python -m src.evaluation.verify_datasets --expect-full
```

The grids are conservative defaults in `configs\attacks.yaml` (epsilon 2/4/8, 10 iterations, step 1/255, mu 1.0).
Change them there or with `--epsilons-255`, `--iterations`, `--step-size-255`, `--decay`; every setting has its own
folder (MI-FGSM folders end in `_mu_1`), so nothing is overwritten.

Existing `metadata.csv` files for FGSM/PGD get a one-time `.bak` because the column list grew.

## 3. Poisoning

```powershell
# Quick try outside Data/
python -m src.poisoning.generate_poisoned --method label_flipping --rates 10 --limit 20 --output-root $env:TEMP\poison_check
python -m src.poisoning.generate_poisoned --method backdoor --rates 10 --limit 20 --output-root $env:TEMP\poison_check
python -m src.evaluation.verify_poisoning --roots (Get-ChildItem $env:TEMP\poison_check -Recurse -Filter metadata.csv).Directory.FullName

# Real generation and verification
python -m src.poisoning.generate_poisoned --method label_flipping
python -m src.poisoning.generate_poisoned --method backdoor
python -m src.evaluation.verify_poisoning --expect-full
python -m src.evaluation.verify_datasets --raw-manifest check
```

Expected: `TOTAL: ALL OK`; flipped counts per class equal rate % of the class; nesting is confirmed across rates;
`Raw dataset: ... UNCHANGED`.

Notes:

- The poisoned sets are copies (about the size of the train set each), so the raw dataset is never touched.
  `Data\Poisoned_dat\Backdoor\triggered_valid` is the validation set with the trigger on every image (true labels
  kept); it is for measuring the attack success rate in Step 4.
- Re-running with the same settings skips finished folders. Changed settings are refused unless `--overwrite`
  (which deletes and rebuilds only that generated folder).
- Backdoor with 1 % on a 7 000 image train set poisons about 70 images, 5 % about 350, 10 % about 700.

Train on a poisoned set (the models and results go to their own folders; `Models\resnet50` is untouched):

```powershell
python -m src.training.train --model resnet50 --run-name resnet50_labelflip_10 --train-root Data\Poisoned_dat\Label_Flipping\rate_10 --limit 8 --epochs 1 --no-pretrained
```

Expected: trains on `Data\Poisoned_dat\Label_Flipping\rate_10\train` and validates on `Data\Raw_dat\rvf10k\valid`
(both printed at the start). Remove `--limit` / `--epochs` / `--no-pretrained` for a real run. For a backdoor set add
`--horizontal-flip 0 --color-jitter 0` (a flip moves the fixed trigger). To attack or evaluate
such a model afterwards use `--model resnet50 --checkpoint Models\resnet50_labelflip_10\best.pth --model-tag resnet50_labelflip_10`.

## What to report back

- Any traceback, and the first line that says `FAIL`/`PROBLEM` in the verification output.
- Whether the existing Gaussian folders were skipped or regenerated.
- How the blur / motion blur / occlusion images look.
