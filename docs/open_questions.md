# Open questions and things to tune

The full list of remaining tasks is in `docs/handoff.md`; this file keeps the detail on the open technical points.

Items that do not block the current step but need a decision or a later fix.

## Torch version

- `src/training/trainer.py` creates the mixed-precision scaler with `torch.amp.GradScaler("cuda", ...)`
  (torch >= 2.3) and falls back to `torch.cuda.amp.GradScaler` on older versions, so an old torch should still
  work. Mixed precision is off by default (`train.amp: false`), so it only matters if you turn it on.
  Not tested on any torch version yet; if the smoke test fails with a torch API error, report the version
  (`python -c "import torch; print(torch.__version__)"`).
- `torch.load(..., weights_only=True)` needs torch >= 1.13.

## To tune

- ViT-B/16 learning rate (5e-5) and weight decay (0.01) in `configs/training/vit_b_16.yaml` are starting values
  and have not been tuned. Tune them after a first ViT run (Step 2 checks, section 5).

## To decide later

- Defense settings are starting values, not tuned: Gaussian augmentation (sigmas 1/2/4/8, p 0.5) and adversarial
  training (PGD epsilon 4/255, 5 iterations, 50 % of each batch). The augmentation noise is not rounded to 8 bits,
  unlike the saved Gaussian datasets (a negligible difference).
- Test split: done in Step 6 (half of the raw `valid` folder, `python -m src.data.splits`).
- Step 6 starting values to tune after the first real runs: sanitization thresholds, black-box step sizes and block/population
  sizes (`configs/attacks.yaml`), AugMix severity (`configs/training/*.yaml`); see `docs/step_5_checks.md`.
- BIM, MI-FGSM and backdoor parameters (Step 3) are conservative defaults kept in `configs/`.
