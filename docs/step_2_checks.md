# Step 2 checks: data, models and training pipeline

Nothing from this step has been run yet. Run in order, from the project root, in `AML_project`.

```powershell
conda activate AML_project
pip install -r requirements.txt
```

## 1. Dataset layout

If `Data\Raw_dat\rvf10k` does not exist yet:

```powershell
python -m scripts.download_dataset
```

The code expects `Data\Raw_dat\rvf10k\train\{fake,real}` and `Data\Raw_dat\rvf10k\valid\{fake,real}`; the
first check of the smoke test below fails if this layout is not there.

## 2. Training pipeline smoke test (does not touch Models/ or results/)

```powershell
python -m src.evaluation.verify_training --model resnet50
python -m src.evaluation.verify_training --model vit_b_16 --limit 4
```

Expected: 14 lines starting with `[PASS]` and `RESULT: ALL CHECKS PASSED` (11 for the training pipeline, plus the 3
defense checks added in Step 4). The training checks cover dataset loading and
class mapping, preprocessing (identical to the attack/evaluation pipeline), model forward/backward,
optimizer/scheduler, metrics, a 1-epoch run, output
folders, loading `best.pth` through the attack-pipeline loader, resume, overwrite protection, reproducibility and
consistency with `configs\models.yaml`.

Things that may need fixing if a check fails:

| Failing check | Likely cause |
|---|---|
| Dataset loading | Layout from step 1 is wrong, or class folders are not named `fake` / `real`. |
| Smoke training | Missing `scikit-learn` / `matplotlib`, or another torch API difference (mixed precision already falls back for torch < 2.3). |
| Reproducibility | GPU non-determinism; the tolerance is 1e-5 on epoch-1 losses. Re-run with CPU to confirm it is only the GPU. |
| Consistency with models.yaml | A value was changed in one config only. Training and `configs\models.yaml` must agree on `num_classes`, `head_dropout`, `norm`, `image_size`, `interpolation`. |

## 3. Pretrained weights download (first use only)

```powershell
python -c "from src.models.factory import create_model; create_model('resnet50', pretrained=True); create_model('vit_b_16', pretrained=True); print('weights cached')"
```

Expected: `weights cached` (torchvision downloads and caches the ImageNet weights).

## 4. Existing model with the new preprocessing

The new training code and the attack/evaluation code must preprocess images identically. Evaluate your
existing model on the clean validation images:

```powershell
python -m src.evaluation.evaluate --model resnet50 --skip-robustness --skip-backdoor
```

Expected: the printed `Clean validation: accuracy` (also in `results\evaluation\resnet50\clean.json`) equals the
best validation accuracy printed by your original training run. A clear gap means preprocessing differs from
the original training script.

## 5. Real training run (optional, only when you want a new model)

`Models\resnet50\best.pth` already holds your trained model and training refuses to overwrite it. To train a new
one without touching it:

```powershell
python -m src.training.train --model resnet50 --model-dir Models\resnet50_retrain --results-dir results\training\resnet50_retrain
python -m src.training.train --model resnet50 --model-dir Models\resnet50_retrain --results-dir results\training\resnet50_retrain --resume   # continue an interrupted run
```

Expected per epoch: a line with train/validation loss and accuracy plus precision, recall and F1; at the end
`Models\...\best.pth`, `last.pth`, `config.yaml` and `results\training\...\experiment_001\` with `history.csv`,
`metrics.json` and `plots\`.

The ViT-B/16 run uses `configs\training\vit_b_16.yaml`. Its learning rate (5e-5) and weight decay (0.01) are
starting values, not tuned: expect to adjust them after a first run.

## Known limits

- Resuming restores the model, optimizer, scheduler and history, but not the exact random-number state, so a
  resumed run is not bit-identical to an uninterrupted one.
- There is no test split yet (`get_dataloaders` only builds train and valid).
- Mixed precision is off by default (`train.amp: false`) to match the original script.
