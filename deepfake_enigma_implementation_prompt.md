# Extend Existing DeepFake Enigma Repository

Inspect my existing repository before making any changes. Understand its
architecture, reuse existing code and preserve all working
implementations. Do not create a new project or unnecessarily rewrite
existing modules.

## 1. Models and defenses

Maintain these seven experimental configurations:

1.  Baseline.
2.  Label-flipping poisoned model.
3.  Backdoor-poisoned model.
4.  Adversarial robust training (existing).
5.  Gaussian noise augmentation (existing).
6.  Data sanitization (implement poisoning detection, including
    label-flipping analysis and activation clustering for backdoors).
7.  AugMix (implement corruption-oriented training augmentation).

## 2. Attacks

Preserve and integrate these attacks.

### White-box

-   FGSM
-   PGD
-   I-FGSM / BIM
-   MI-FGSM

### Black-box

-   Finite Differences
-   NES (Natural Evolution Strategies)
-   Boundary Attack

Ensure black-box attacks use the correct oracle access: probability
scores for score-based attacks and predicted labels for decision-based
attacks. Record query counts, attack success, perturbation magnitude and
execution time.

## 3. Image corruptions

Preserve these seven corruptions:

-   Gaussian blur
-   Gaussian noise
-   JPEG compression
-   Brightness
-   Contrast
-   Motion blur
-   Occlusion

Support configurable severity levels and reproducible generation.

## 4. Unified evaluation

Implement a pipeline to evaluate all seven models against:

-   Clean test data.
-   All seven image corruptions.
-   All four white-box attacks.
-   All three black-box attacks.

Additionally:

-   Evaluate backdoor attack success rate (ASR) using triggered test
    images.
-   Compare the sanitized model against the backdoor model.
-   Implement cross-model transferability experiments between ResNet50
    and ViT-B/16.

Use consistent test data, attack parameters and corruption severities
across models.

## 5. Metrics and reporting

Report:

-   Accuracy, precision, recall, F1 and ROC-AUC.
-   Confusion matrices.
-   Adversarial accuracy and attack success rate.
-   Backdoor ASR.
-   Black-box query counts.
-   Model size, inference time and computational overhead.

Save results in CSV/JSON and generate comparison plots.

## 6. Technical requirements

-   Maintain compatibility with ResNet50 and ViT-B/16.
-   Support my Windows PowerShell and existing Conda environment.
-   Preserve the original RVF10K dataset and existing splits.
-   Keep generated data in separate directories.
-   Optimize for my NVIDIA RTX 3060 Laptop GPU with 6 GB VRAM.
-   Include smoke-test options and configurable batch sizes/query
    budgets.
-   Cache generated attacks and corruptions to avoid unnecessary
    computation.
-   Do not automatically launch expensive training or full evaluations.
-   **All model training must run locally on my own Windows PC**, using
    my NVIDIA RTX 3060 Laptop GPU, CUDA and existing Conda environment.
    Do not use cloud GPUs, external training services, remote machines
    or hosted notebooks.
-   Keep datasets, checkpoints, training processes and generated results
    on my local device.
-   Configure batch sizes, mixed precision and memory usage to fit my
    GPU.
-   Do not automatically start training; provide commands so I can
    launch and control each training experiment locally.

## 7. Implementation workflow

First inspect the repository and present a short implementation plan.
Then implement incrementally, testing each component.

Update the README with the new functionality and provide complete
PowerShell commands to run everything.

At the end, summarize:

-   Files created and modified.
-   New functionality.
-   Commands to execute each experiment.
-   Test results and remaining limitations.

**Important:** Preserve existing functionality, reuse existing
implementations, avoid unnecessary dependencies and never claim an
implementation works without testing it.


Additionally, the images are 256x256, adapt the models so that their inputs are this size.