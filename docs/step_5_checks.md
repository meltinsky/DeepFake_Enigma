# Step 5 checks: 256x256 models, test split, black-box attacks, sanitization, AugMix, unified evaluation

Run in order, from the project root, in `AML_project`. Steps 1 to 4 are assumed to work (they were run on another
computer); this step changes how they are used, so a few things from before no longer apply (section 1).

## What was tested here, and what was not

- Tested in the development workspace (no torch, no data): the valid/test split logic on a synthetic dataset
  (disjoint halves, deterministic, refuses to overwrite, `test/...` path mapping) and that every file byte-compiles.
- Not run anywhere yet: everything that needs torch, scikit-learn or the real dataset: the 256x256 ViT, AugMix,
  black-box attacks, sanitization, the new evaluation and report parts, and the extended `verify_training` and
  `tests` checks. Everything below is the first real run; send me the output of whatever fails.

## 1. What changed for existing data and models

- **Input size is 256x256** (the native size of RVF10K; no resizing happens any more). ResNet50 and ViT-B/16 must be trained
  again at 256. The ViT keeps the ImageNet weights and interpolates its position embeddings from 14x14 to 16x16 patches.
- Existing 224x224 adversarial datasets (`Data\Adversarial_dat`) are **skipped by the evaluation** (with a warning) because
  their input size differs. Move or delete them and regenerate with the new models (README step 6).
- **There is now a `test` split** (half of the raw `valid` folder). `valid` means the other half. Generators default to
  `--splits test`. The old Gaussian dataset was made for the whole `valid` folder: the evaluation still uses it (it picks the
  test images by the manifest), but `verify_datasets --expect-full` will report count mismatches for it. Regenerate it with
  `--splits test` (the old folders are not touched; the evaluation ignores duplicate images).
- Mixed precision is on by default and the default batch sizes changed (ResNet50 training 32, ViT 16, attacks and evaluation 16).

## 2. Split, smoke tests and unit tests

```powershell
python -m src.data.splits
python -m src.evaluation.verify_training --model resnet50 --limit 4
python -m src.evaluation.verify_training --model vit_b_16 --limit 4
python -m tests.test_attack_methods
```

Expected:

- `src.data.splits`: one line per class with the number of `valid` and `test` images; the two halves of each class differ by
  at most one image. A second run refuses to overwrite the manifest (that is intended).
- `verify_training`: 19 `[PASS]` lines. New ones: `Input size (256x256)`, `valid/test split` (halves are disjoint and add up
  to the raw valid folder), `ViT position embeddings`, `Defense: AugMix`, `Defense: sanitization exclusion list`; the
  last training check now runs one epoch with all three training-time defenses at once.
- `tests.test_attack_methods`: the previous output plus a `BLACK-BOX ATTACKS` block with one line per attack
  (`fd`, `nes`, `boundary`: successes out of 6 random images and mean queries below the budget of 300) and
  `ALL TESTS PASSED`. These tests check query accounting (queries counted = images served to the model), the strict
  budget, label-only access for the boundary attack, the L-infinity bound, the 8-bit grid and reproducibility.

## 3. GPU memory (RTX 3060, 6 GB)

Watch `nvidia-smi` during the first minute of a real training run. If it runs out of memory:

```powershell
python -m src.training.train --model resnet50 --batch-size 16
python -m src.training.train --model vit_b_16 --batch-size 8
```

White-box attacks and evaluation accept `--batch-size` too. Adversarial training is the most memory-hungry run (the PGD
step runs in fp32); use `--batch-size 16` for it if needed.

## 4. Training the seven configurations

Commands: README, workflow steps 1 to 4. Run names matter only as a convention (`resnet50_sanitized_backdoor_5` etc.),
because the report pairs `X_sanitized_Y` with `X_Y`. After each run look at `results\training\<run>\experiment_001\history.csv`
(the `epoch_seconds` column is used for the training-overhead table).

## 5. Sanitization

```powershell
python -m src.defenses.sanitize --method backdoor --rate 5 --model resnet50 --checkpoint Models/resnet50_backdoor_5/best.pth --model-tag resnet50_backdoor_5
Get-Content Data\Sanitized_dat\Backdoor\rate_5\summary.json
```

What to look at in `summary.json`:

- `ground_truth`: precision and recall of the detection against the real poisoned images (written only to judge the defense).
  For the backdoor with a 4x4 white patch a good run has recall close to 1 and precision well above the poison rate.
- `detector.classes.<class>`: `smaller_cluster_fraction` and `silhouette` for `fake` and `real`. Only the target class
  (`real`) should be flagged. If nothing is flagged, lower `--silhouette-threshold` (default 0.2) or raise
  `--size-threshold` (default 0.35); if `fake` is flagged too, do the opposite. Rerun with `--overwrite`.

For label flipping check `detector.out_of_fold_accuracy` (accuracy of the cross-validated classifier against the poisoned
labels) and the same precision/recall. `--label-method disagree` flags more images (higher recall, lower precision). If the
detection is weak with the frozen ImageNet features, try `--feature-source checkpoint --checkpoint Models/resnet50_labelflip_10/best.pth --model-tag resnet50_labelflip_10`
(a model that has partly memorized the flipped labels, so usually worse).

Then train the sanitized model (README step 4) and compare it with the poisoned one in `sanitized_vs_poisoned.csv`:
the backdoor ASR should fall to about the `clean_target_rate`, with a similar clean accuracy.

## 6. Black-box attacks

```powershell
python -m src.attacks.run_blackbox --model resnet50 --smoke
```

Expected: three blocks (`FD`, `NES`, `Boundary`), each ending with `attacked now: 4 | cached: 0 ...` and a summary in
`results\smoke\resnet50\blackbox.csv`. Rerunning the same command must print `attacked now: 0 | cached: 4` (cache works).
Sanity checks on the real run (100 images, 1000 queries):

- `mean_queries` never exceeds `max_queries` (1000); `Boundary` spends a few queries on initialization and a binary search first.
- `FD` and `NES`: `attack_success_rate` equals `attack_success_rate_within_eps` and `mean_linf_255` is at most 8.
- `Boundary` reaches `attack_success_rate` near 1 whenever initialization works (it always ends misclassified) but
  `attack_success_rate_within_eps` can be much lower: it does not enforce the L-infinity budget.
- `adversarial_accuracy` is below `clean_accuracy`; images the model already gets wrong are not attacked (`n_attacked < n`).
- The adversarial PNGs are in `Data\Blackbox_dat\<attack>\<model_tag>\eps_8_255_q_1000\test\...`.

If FD or NES succeed very rarely, that is plausible with 1000 queries on a 196,608-dimensional input; the parameters
(`attack_resolution`, `block_size`, `population`, `step_255`, ...) are in `configs\attacks.yaml` and each change gets its
own cache (the per-image signature includes them).

## 7. Evaluation

```powershell
python -m src.evaluation.evaluate --model resnet50 --smoke
```

Expected: clean metrics on 16 test images, the generated datasets that exist for the test split, the black-box smoke run,
the backdoor ASR if `Data\Poisoned_dat\Backdoor\triggered_valid` exists, and `Efficiency: ... ms/image`; everything is
written to `results\smoke\resnet50` (`clean.json`, `robustness.csv`, `blackbox.csv`, `backdoor.csv`, `efficiency.json`).
`robustness.csv` now has `attack_success_rate` (share of the correctly classified images that become wrong) and
`perturbed_confusion_matrix`. Warnings you may see and what they mean:

- `adversarial images were made for another input size ... skipped`: old 224x224 data (section 1).
- `No generated datasets found`: nothing was generated for the `test` split yet (README steps 5 and 6).

Then the full evaluation of every model (README step 7) and `python -m src.evaluation.report`.

## 8. Report

`results\evaluation\report\report.md` plus the CSV tables and plots listed at the top of `src\evaluation\report.py`. New in
this step: `blackbox_summary.csv`, `blackbox_success.png`, `blackbox_queries.png`, `sanitization_summary.csv`,
`sanitized_vs_poisoned.csv`, `efficiency_table.csv`, `efficiency.png`, `confusion_matrices.png`. The report only builds
tables and figures; interpreting them is up to you.

## 9. Hardware profiles, stopping rules and the overnight pipeline (added later)

Also not run yet. Check in this order:

```powershell
python -c "from src.utils.hardware import get_profile; print(get_profile())"      # detected profile and its values
python -m src.training.train --model resnet50 --run-name try_stop --limit 8 --epochs 3 --time-limit-hours 0.0003 --no-pretrained
python -m src.training.train --model resnet50 --run-name try_stop --resume --time-limit-hours 1 --epochs 3
python -m src.pipeline.run_all --list
```

- `get_profile`: `l40s_48gb` on the L40S, `rtx3060_6gb` on the laptop, `apple_silicon` on a Mac with Metal; force another with
  `--profile` or `DEEPFAKE_PROFILE`. The line `Model: ... | batch size N | workers W` at the start of every training shows what was applied.
- First training command: stops with `Time limit reached ...` after one epoch (limit about 1 s), `Models\try_stop\training_state.json`
  says `completed` / `time_limit`. Second command: `Resuming ... from epoch 1` and finishes epochs 2 and 3 (`max_epochs`).
  Delete `Models\try_stop` and `results\training\try_stop` afterwards.
- `history.csv` now has `train_seconds`, `val_seconds` and `elapsed_seconds` columns; `training_state.json` has the total seconds.
- Plateau: in a real run look for `Plateau: no meaningful improvement for 6 epochs (after N min): stopping.` It cannot appear
  before 8 epochs and 20 minutes. If models stop too early or too late change `patience`, `min_delta`, `loss_rel_delta`,
  `min_epochs`, `min_minutes` in `configs\training\resnet50.yaml`.
- Pipeline: `--list` prints every step as `pending`. Start it with `python -m src.pipeline.run_all`; interrupt it with Ctrl+C
  during a training step and start it again: it must print `SKIP` for finished steps and the training must say `Resuming`.
  Look at `results\pipeline\pipeline.log` and `results\pipeline\timings.csv`. To test the retry logic cheaply, point a step at a
  failing command (for example rename `configs\corruptions.yaml` temporarily): three `FAIL` lines, then `PIPELINE STOPPED`.
- On the Mac: if an operator is missing in Metal PyTorch falls back to the CPU (slower, with a warning); if MPS training fails with
  a numerical error, rerun with `--profile cpu` on a tiny `--limit` to see whether the problem is the backend.

## 10. Time estimate, live status, notifications, predictions and statistics (added later)

Not run yet either (the status page, the statistics code and the pipeline listing were tested without torch on synthetic data).

```powershell
python -m src.pipeline.estimate --quick
python -m src.pipeline.estimate --budget-hours 10
python -m src.pipeline.status
```

- `estimate`: prints measurements and a table per phase (setup, verify, data, corruptions, training, sanitize, attack, evaluate,
  report) with low / expected / high hours, the expected finish and `results\pipeline\estimate.json`. Check the measured epoch time
  (`Epoch time: plain ... s`) against what the first real epoch takes; if they differ by more than ~30 %, tell me. A
  `[WARNING] ... does NOT fit into GPU memory` means the batch size of the profile is too big for this GPU.
- `status`: before a run it lists everything as pending; during a run open `results\pipeline\status.html` (updates every 20 s) or run
  `python -m src.pipeline.status --watch` in a second terminal. Time left appears once `estimate.json` exists.
- Notifications: `$env:PIPELINE_WEBHOOK_URL = "https://ntfy.sh/<private-topic>"`, set `provider: ntfy` in `configs\pipeline.yaml`, subscribe to the
  topic in the ntfy app, and start any short pipeline step (`--only "^setup/"` does not notify; stop a run with Ctrl+C to get
  the `interrupted` message).
- Statistics: after `python -m src.evaluation.evaluate --model resnet50 --smoke` there is a `results\smoke\resnet50\predictions.csv.gz`
  (open with 7-Zip or `python -c "import pandas as pd; print(pd.read_csv(r'results/smoke/resnet50/predictions.csv.gz').head())"` if pandas is
  installed). After the real evaluations `python -m src.evaluation.report` writes `confidence_intervals.csv`, `significance_vs_baseline.csv`
  and `clean_accuracy_ci.png`; models without a predictions file are skipped with a message. The report must say "significantly" only
  where the Holm-adjusted p-value is below 0.05; with 8 models and ~45 settings each, expect many settings to be not significant.

## 11. If something fails

Send me the full traceback and, for numerical problems, the command and the `summary.json` / `blackbox.csv` involved. The
places most likely to need a fix, because they were written without being able to run them: torchvision's `AugMix` and
`ViT_B_16_Weights.get_state_dict` on your torchvision version, `torch.utils.flop_counter` (the FLOPs entry is simply
`null` on old torch), the sanitization thresholds (section 5) and the black-box step sizes (section 6).
