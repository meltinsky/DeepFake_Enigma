# Step 1 checks: project structure

Nothing from this step has been run yet (the development workspace has no torch and no data).
Run everything below once, from the project root, in the `AML_project` environment, and note what fails.

```powershell
conda activate AML_project
cd "<project root>"
```

## 0. Preparation

```powershell
# The trained model moves from checkpoints/ to Models/ (original is kept)
New-Item -ItemType Directory -Force Models\resnet50 | Out-Null
Copy-Item checkpoints\best_resnet_deepfake.pth Models\resnet50\best.pth

# Folder `checkpoints/` is no longer used by any code; delete it yourself once everything below passes.
pip install -r requirements.txt
```

## 1. Attack sanity test

```powershell
python -m tests.test_attack_methods
```

Expected: ends with `ALL TESTS PASSED`.

## 2. Entry points start

```powershell
python -m src.attacks.generate_fgsm --help
python -m src.attacks.generate_pgd --help
python -m src.corruptions.generate_corruptions --help
python -m src.evaluation.evaluate --help
python -m src.evaluation.verify_datasets --help
```

Expected: each prints its usage. A `ModuleNotFoundError` or `ImportError` means an import path is wrong.

## 3. Attack generation with the real model (temporary output, existing data untouched)

```powershell
python -m src.attacks.generate_fgsm --model resnet50 --splits valid --limit 4 --output-root $env:TEMP\fgsm_check
python -m src.attacks.generate_pgd  --model resnet50 --splits valid --limit 4 --output-root $env:TEMP\pgd_check
python -m src.evaluation.verify_datasets --roots $env:TEMP\fgsm_check $env:TEMP\pgd_check
```

Expected: both generators finish with `errors: 0`; `verify_datasets` prints `RESULT: OK` for each root and
`bound violations=0`.

## 4. Gaussian reproducibility against the existing dataset

```powershell
$root = (Get-Location).Path
python -m src.corruptions.generate_corruptions --corruption gaussian --splits valid --limit 4 --levels 4 --output-root $env:TEMP\g_check
Push-Location $env:TEMP\g_check\Gaussian\sigma_4_255
Get-ChildItem -Recurse -Filter *.png | ForEach-Object {
    $rel = (Resolve-Path -Relative $_.FullName).Substring(2)
    $old = Join-Path "$root\Data\Corrupted_dat\Gaussian\sigma_4_255" $rel
    if ((Get-FileHash $_.FullName).Hash -eq (Get-FileHash $old).Hash) { "SAME $rel" } else { "DIFF $rel" }
}
Pop-Location
```

Expected: every line is `SAME`. A `DIFF` means the refactored seed/noise code no longer reproduces the existing
images (a different Pillow/numpy version can also change the PNG bytes; compare pixel values before concluding).

## 5. Existing datasets are still recognized (optional, writes to Data/)

This confirms the refactor did not change the settings/signatures of the existing FGSM and PGD outputs.
It rewrites `metadata.csv` (and creates `metadata.csv.bak` once), so keep a copy first:

```powershell
Copy-Item Data\Adversarial_dat\FGSM\resnet50\metadata.csv $env:TEMP\fgsm_metadata_backup.csv
python -m src.attacks.generate_fgsm --model resnet50 --splits valid
```

Expected: every setting prints `0 batch(es) to generate, N images up to date`.
If it regenerates instead, a setting differs from the original run. If it stops with "already holds images
generated with a different checkpoint", `Models\resnet50\best.pth` is not the checkpoint that generated the data:
compare `model_checkpoint_sha256` in the metadata with the SHA printed at the start of the run.

## 6. Evaluation

```powershell
python -m src.evaluation.evaluate --model resnet50
```

Expected: the clean validation metrics, then one line per dataset/setting, and `results\evaluation\resnet50\`
with `clean.json` and `robustness.csv`; the clean accuracy equals the validation accuracy of your trained model.

## What to report back

- Any traceback (copy the last lines).
- Any `DIFF` in step 4 or regeneration in step 5.
- Whether `Data\Corrupted_dat\Gaussian\metadata.csv.bak` / `Data\Adversarial_dat\...\metadata.csv.bak` appeared
  (expected: yes, after the first rewrite).
