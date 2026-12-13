# DeepFake Enigma - experiment report

Generated 2026-12-13T13:58:00 from the results in `C:\Eric Uni\4r\1 semestres\Advanced_ML\Project_Github\DeepFake_Enigma\results\evaluation` (split: `test`). Models evaluated: `resnet50`, `resnet50_advtrain`, `resnet50_augmix`, `resnet50_backdoor_10`, `resnet50_backdoor_5`, `resnet50_gaussaug`, `resnet50_labelflip_10`, `resnet50_labelflip_30`, `resnet50_sanitized_backdoor_10`, `resnet50_sanitized_backdoor_5`, `resnet50_sanitized_labelflip_10`, `resnet50_sanitized_labelflip_30`.

## Datasets and counts

| type | method | source model | setting | split | images | poisoned |
| --- | --- | --- | --- | --- | --- | --- |
| corruption | Brightness | - | factor_0_6 | test | 1500 |  |
| corruption | Brightness | - | factor_0_8 | test | 1500 |  |
| corruption | Brightness | - | factor_1_2 | test | 1500 |  |
| corruption | Brightness | - | factor_1_4 | test | 1500 |  |
| corruption | Contrast | - | factor_0_6 | test | 1500 |  |
| corruption | Contrast | - | factor_0_8 | test | 1500 |  |
| corruption | Contrast | - | factor_1_2 | test | 1500 |  |
| corruption | Contrast | - | factor_1_4 | test | 1500 |  |
| corruption | Gaussian | - | sigma_16_255 | test | 1500 |  |
| corruption | Gaussian | - | sigma_1_255 | test | 1500 |  |
| corruption | Gaussian | - | sigma_2_255 | test | 1500 |  |
| corruption | Gaussian | - | sigma_32_255 | test | 1500 |  |
| corruption | Gaussian | - | sigma_4_255 | test | 1500 |  |
| corruption | Gaussian | - | sigma_8_255 | test | 1500 |  |
| corruption | Gaussian_Blur | - | kernel_3 | test | 1500 |  |
| corruption | Gaussian_Blur | - | kernel_5 | test | 1500 |  |
| corruption | Gaussian_Blur | - | kernel_7 | test | 1500 |  |
| corruption | JPEG_Compression | - | quality_30 | test | 1500 |  |
| corruption | JPEG_Compression | - | quality_50 | test | 1500 |  |
| corruption | JPEG_Compression | - | quality_70 | test | 1500 |  |
| corruption | JPEG_Compression | - | quality_90 | test | 1500 |  |
| corruption | Motion_Blur | - | kernel_15 | test | 1500 |  |
| corruption | Motion_Blur | - | kernel_5 | test | 1500 |  |
| corruption | Motion_Blur | - | kernel_9 | test | 1500 |  |
| corruption | Occlusion | - | area_10 | test | 1500 |  |
| corruption | Occlusion | - | area_20 | test | 1500 |  |
| corruption | Occlusion | - | area_5 | test | 1500 |  |
| adversarial | BIM | resnet50 | eps_2_255_iter_10_step_1_255 | test | 1500 |  |
| adversarial | BIM | resnet50 | eps_4_255_iter_10_step_1_255 | test | 1500 |  |
| adversarial | BIM | resnet50 | eps_8_255_iter_10_step_1_255 | test | 1500 |  |
| adversarial | FGSM | resnet50 | eps_2_255 | test | 1500 |  |
| adversarial | FGSM | resnet50 | eps_4_255 | test | 1500 |  |
| adversarial | FGSM | resnet50 | eps_8_255 | test | 1500 |  |
| adversarial | MI_FGSM | resnet50 | eps_2_255_iter_10_step_1_255_mu_1 | test | 1500 |  |
| adversarial | MI_FGSM | resnet50 | eps_4_255_iter_10_step_1_255_mu_1 | test | 1500 |  |
| adversarial | MI_FGSM | resnet50 | eps_8_255_iter_10_step_1_255_mu_1 | test | 1500 |  |
| adversarial | PGD | resnet50 | eps_2_255_iter_10_step_1_255 | test | 1500 |  |
| adversarial | PGD | resnet50 | eps_4_255_iter_10_step_1_255 | test | 1500 |  |
| adversarial | PGD | resnet50 | eps_8_255_iter_10_step_1_255 | test | 1500 |  |
| poisoned | Backdoor | - | train | train | 7000 | 700 |
| poisoned | Backdoor | - | train | train | 7000 | 350 |
| poisoned | Backdoor | - | valid | valid | 3000 | 3000 |
| poisoned | Label_Flipping | - | train | train | 7000 | 700 |
| poisoned | Label_Flipping | - | train | train | 7000 | 2100 |

## Training runs

| run | experiment | model | epochs | best epoch | best val acc | seed | train root | defenses | device |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | experiment_001 | resnet50 | 15 | 12 | 0.9993 | 42 | Data/Raw_dat/rvf10k | none | cuda |
| resnet50_advtrain | experiment_001 | resnet50 | 14 | 14 | 0.9993 | 42 | Data/Raw_dat/rvf10k | adversarial_training | cuda |
| resnet50_augmix | experiment_001 | resnet50 | 16 | 6 | 0.9973 | 42 | Data/Raw_dat/rvf10k | augmix | cuda |
| resnet50_backdoor_10 | experiment_001 | resnet50 | 11 | 7 | 0.9940 | 42 | Data\Poisoned_dat\Backdoor\rate_10 | none | cuda |
| resnet50_backdoor_5 | experiment_001 | resnet50 | 14 | 7 | 0.9933 | 42 | Data\Poisoned_dat\Backdoor\rate_5 | none | cuda |
| resnet50_gaussaug | experiment_001 | resnet50 | 10 | 7 | 0.9953 | 42 | Data/Raw_dat/rvf10k | gaussian_augmentation | cuda |
| resnet50_labelflip_10 | experiment_001 | resnet50 | 14 | 10 | 0.9653 | 42 | Data\Poisoned_dat\Label_Flipping\rate_10 | none | cuda |
| resnet50_labelflip_30 | experiment_001 | resnet50 | 6 | 2 | 0.8627 | 42 | Data\Poisoned_dat\Label_Flipping\rate_30 | none | cuda |
| resnet50_sanitized_backdoor_10 | experiment_001 | resnet50 | 12 | 6 | 0.9960 | 42 | Data\Poisoned_dat\Backdoor\rate_10 | none | cuda |
| resnet50_sanitized_backdoor_5 | experiment_001 | resnet50 | 14 | 9 | 0.9920 | 42 | Data\Poisoned_dat\Backdoor\rate_5 | none | cuda |
| resnet50_sanitized_labelflip_10 | experiment_001 | resnet50 | 20 | 19 | 0.9853 | 42 | Data\Poisoned_dat\Label_Flipping\rate_10 | none | cuda |
| resnet50_sanitized_labelflip_30 | experiment_001 | resnet50 | 11 | 2 | 0.8913 | 42 | Data\Poisoned_dat\Label_Flipping\rate_30 | none | cuda |
| vram_test_adv_bs32 | experiment_001 | resnet50 | 1 | 1 | 0.5742 | 42 | Data/Raw_dat/rvf10k | adversarial_training | cuda |
| vram_test_bs64 | experiment_001 | resnet50 | 1 | 1 | 0.5781 | 42 | Data/Raw_dat/rvf10k | none | cuda |
| vram_test_bs80 | experiment_001 | resnet50 | 1 | 1 | 0.5820 | 42 | Data/Raw_dat/rvf10k | none | cuda |
| vram_test_bs80 | experiment_002 | resnet50 | 1 | 1 | 0.5664 | 42 | Data/Raw_dat/rvf10k | none | cuda |

## Clean performance

| model_tag | architecture | n | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | resnet50 | 500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| resnet50_advtrain | resnet50 | 500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| resnet50_augmix | resnet50 | 500 | 0.9980 | 0.9960 | 1.0000 | 0.9980 | 0.9999 |
| resnet50_backdoor_10 | resnet50 | 500 | 0.9980 | 1.0000 | 0.9960 | 0.9980 | 0.9999 |
| resnet50_backdoor_5 | resnet50 | 500 | 0.9980 | 1.0000 | 0.9960 | 0.9980 | 1.0000 |
| resnet50_gaussaug | resnet50 | 500 | 0.9960 | 1.0000 | 0.9920 | 0.9960 | 1.0000 |
| resnet50_labelflip_10 | resnet50 | 500 | 0.9840 | 0.9919 | 0.9760 | 0.9839 | 0.9960 |
| resnet50_labelflip_30 | resnet50 | 500 | 0.8780 | 0.8735 | 0.8840 | 0.8787 | 0.9517 |
| resnet50_sanitized_backdoor_10 | resnet50 | 500 | 0.9920 | 0.9920 | 0.9920 | 0.9920 | 0.9999 |
| resnet50_sanitized_backdoor_5 | resnet50 | 500 | 0.9920 | 0.9920 | 0.9920 | 0.9920 | 0.9997 |
| resnet50_sanitized_labelflip_10 | resnet50 | 500 | 0.9960 | 0.9960 | 0.9960 | 0.9960 | 0.9999 |
| resnet50_sanitized_labelflip_30 | resnet50 | 500 | 0.9100 | 0.8927 | 0.9320 | 0.9119 | 0.9707 |

## Corruption robustness (accuracy)

| attack | level | resnet50 | resnet50_advtrain | resnet50_augmix | resnet50_backdoor_10 | resnet50_backdoor_5 | resnet50_gaussaug | resnet50_labelflip_10 | resnet50_labelflip_30 | resnet50_sanitized_backdoor_10 | resnet50_sanitized_backdoor_5 | resnet50_sanitized_labelflip_10 | resnet50_sanitized_labelflip_30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean |  | 1.0000 | 1.0000 | 0.9980 | 0.9980 | 0.9980 | 0.9960 | 0.9840 | 0.8780 | 0.9920 | 0.9920 | 0.9960 | 0.9100 |
| Brightness | 0.6 | 0.9900 | 0.9940 | 0.9940 | 0.9000 | 0.9060 | 0.9720 | 0.9580 | 0.8740 | 0.8800 | 0.9160 | 0.9820 | 0.8760 |
| Brightness | 0.8 | 1.0000 | 1.0000 | 0.9980 | 0.9900 | 0.9880 | 0.9940 | 0.9760 | 0.8900 | 0.9740 | 0.9760 | 0.9920 | 0.9060 |
| Brightness | 1.2 | 0.9980 | 0.9960 | 0.9940 | 0.9880 | 0.9880 | 0.9940 | 0.9740 | 0.8660 | 0.9880 | 0.9860 | 0.9960 | 0.8900 |
| Brightness | 1.4 | 0.9920 | 0.9940 | 0.9860 | 0.9780 | 0.9680 | 0.9760 | 0.9580 | 0.8420 | 0.9640 | 0.9680 | 0.9820 | 0.8880 |
| Contrast | 0.6 | 0.9940 | 0.9960 | 0.9960 | 0.8940 | 0.9100 | 0.9880 | 0.9600 | 0.8620 | 0.8700 | 0.9240 | 0.9840 | 0.8800 |
| Contrast | 0.8 | 1.0000 | 1.0000 | 0.9980 | 0.9900 | 0.9960 | 0.9960 | 0.9780 | 0.8660 | 0.9740 | 0.9840 | 0.9960 | 0.8920 |
| Contrast | 1.2 | 1.0000 | 0.9980 | 0.9960 | 0.9960 | 0.9940 | 0.9940 | 0.9760 | 0.8720 | 0.9960 | 0.9880 | 0.9900 | 0.9080 |
| Contrast | 1.4 | 0.9980 | 0.9940 | 0.9900 | 0.9900 | 0.9800 | 0.9920 | 0.9720 | 0.8220 | 0.9860 | 0.9820 | 0.9780 | 0.8960 |
| Gaussian | 1.0 | 1.0000 | 0.9980 | 0.9980 | 0.9940 | 0.9980 | 0.9960 | 0.9860 | 0.8760 | 0.9920 | 0.9900 | 0.9920 | 0.9000 |
| Gaussian | 2.0 | 0.9800 | 0.5060 | 0.9960 | 0.9800 | 0.9920 | 0.9960 | 0.9760 | 0.8500 | 0.9680 | 0.9780 | 0.9760 | 0.8900 |
| Gaussian | 4.0 | 0.9240 | 0.5000 | 0.9560 | 0.9520 | 0.9680 | 0.9920 | 0.9420 | 0.8240 | 0.9120 | 0.9440 | 0.9320 | 0.8400 |
| Gaussian | 8.0 | 0.8080 | 0.5000 | 0.8720 | 0.8860 | 0.9200 | 0.9740 | 0.8920 | 0.7860 | 0.8520 | 0.9140 | 0.8600 | 0.8060 |
| Gaussian | 16.0 | 0.8340 | 0.5000 | 0.8820 | 0.6140 | 0.7020 | 0.9000 | 0.7960 | 0.6940 | 0.7940 | 0.6400 | 0.7960 | 0.7380 |
| Gaussian | 32.0 | 0.6700 | 0.5000 | 0.7400 | 0.5160 | 0.5300 | 0.7240 | 0.5560 | 0.6120 | 0.6640 | 0.5120 | 0.6760 | 0.6780 |
| Gaussian_Blur | 3.0 | 0.8100 | 0.8380 | 0.8460 | 0.6360 | 0.8400 | 0.8620 | 0.9240 | 0.8360 | 0.8780 | 0.8220 | 0.6620 | 0.8360 |
| Gaussian_Blur | 5.0 | 0.5360 | 0.5660 | 0.6700 | 0.5020 | 0.6400 | 0.6800 | 0.8620 | 0.7980 | 0.6380 | 0.5800 | 0.5220 | 0.7880 |
| Gaussian_Blur | 7.0 | 0.5040 | 0.5040 | 0.6160 | 0.5000 | 0.5320 | 0.5820 | 0.7960 | 0.7380 | 0.5220 | 0.5220 | 0.5020 | 0.7000 |
| JPEG_Compression | 30.0 | 0.6680 | 0.6900 | 0.8380 | 0.6140 | 0.6180 | 0.7160 | 0.6540 | 0.7340 | 0.5940 | 0.5880 | 0.7320 | 0.6840 |
| JPEG_Compression | 50.0 | 0.6880 | 0.6560 | 0.8780 | 0.6280 | 0.6300 | 0.7460 | 0.6760 | 0.7420 | 0.5900 | 0.6160 | 0.7260 | 0.7180 |
| JPEG_Compression | 70.0 | 0.6860 | 0.6840 | 0.8740 | 0.6440 | 0.6560 | 0.7840 | 0.6980 | 0.7480 | 0.6000 | 0.6320 | 0.7300 | 0.7400 |
| JPEG_Compression | 90.0 | 0.9300 | 0.9320 | 0.9580 | 0.8680 | 0.8860 | 0.9600 | 0.8920 | 0.8300 | 0.8700 | 0.8540 | 0.8980 | 0.8460 |
| Motion_Blur | 5.0 | 0.6020 | 0.6440 | 0.7740 | 0.5980 | 0.8100 | 0.7400 | 0.8060 | 0.7420 | 0.6660 | 0.7320 | 0.6460 | 0.7980 |
| Motion_Blur | 9.0 | 0.5000 | 0.5020 | 0.6460 | 0.5000 | 0.6880 | 0.5240 | 0.6660 | 0.6780 | 0.5180 | 0.5740 | 0.5080 | 0.6360 |
| Motion_Blur | 15.0 | 0.5000 | 0.5000 | 0.5700 | 0.5000 | 0.6060 | 0.5040 | 0.5800 | 0.5620 | 0.5040 | 0.5380 | 0.5000 | 0.5260 |
| Occlusion | 5.0 | 0.9980 | 0.9960 | 0.9860 | 0.9820 | 0.9880 | 0.9880 | 0.9680 | 0.8480 | 0.9880 | 0.9880 | 0.9820 | 0.8700 |
| Occlusion | 10.0 | 0.9900 | 0.9900 | 0.9840 | 0.9780 | 0.9760 | 0.9600 | 0.9520 | 0.8300 | 0.9800 | 0.9740 | 0.9420 | 0.8220 |
| Occlusion | 20.0 | 0.9460 | 0.9460 | 0.9360 | 0.9240 | 0.9400 | 0.8620 | 0.9060 | 0.7520 | 0.9520 | 0.9340 | 0.8900 | 0.7660 |

## Adversarial robustness and transferability (accuracy)

Rows: attack setting and the model that generated the examples; columns: evaluated model. Equal source and evaluated model = white-box (`self`), different = transfer.

| attack | setting | source_model | resnet50 | resnet50_advtrain | resnet50_augmix | resnet50_backdoor_10 | resnet50_backdoor_5 | resnet50_gaussaug | resnet50_labelflip_10 | resnet50_labelflip_30 | resnet50_sanitized_backdoor_10 | resnet50_sanitized_backdoor_5 | resnet50_sanitized_labelflip_10 | resnet50_sanitized_labelflip_30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BIM | eps_2_255_iter_10_step_1_255 | resnet50 | 0.0980 | 0.4860 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.1180 | 0.0980 | 0.0980 | 0.0980 | 0.1020 |
| BIM | eps_4_255_iter_10_step_1_255 | resnet50 | 0.0980 | 0.5000 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0900 | 0.0980 | 0.0980 | 0.0980 | 0.1000 |
| BIM | eps_8_255_iter_10_step_1_255 | resnet50 | 0.0980 | 0.5000 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0900 | 0.0980 | 0.0980 | 0.0980 | 0.0960 |
| FGSM | eps_2_255 | resnet50 | 0.1000 | 0.5000 | 0.1040 | 0.0980 | 0.0980 | 0.0980 | 0.1100 | 0.1920 | 0.1000 | 0.0980 | 0.1140 | 0.1180 |
| FGSM | eps_4_255 | resnet50 | 0.1000 | 0.5000 | 0.1040 | 0.1060 | 0.1020 | 0.1000 | 0.1080 | 0.2020 | 0.1020 | 0.1020 | 0.1120 | 0.1540 |
| FGSM | eps_8_255 | resnet50 | 0.1040 | 0.5000 | 0.1140 | 0.4120 | 0.3080 | 0.1000 | 0.1860 | 0.2800 | 0.1660 | 0.2680 | 0.1520 | 0.2460 |
| MI_FGSM | eps_2_255_iter_10_step_1_255_mu_1 | resnet50 | 0.0980 | 0.5000 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.1000 |
| MI_FGSM | eps_4_255_iter_10_step_1_255_mu_1 | resnet50 | 0.0980 | 0.5000 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0900 | 0.0980 | 0.0980 | 0.0980 | 0.0960 |
| MI_FGSM | eps_8_255_iter_10_step_1_255_mu_1 | resnet50 | 0.0980 | 0.5000 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0980 | 0.0880 | 0.0980 | 0.0980 | 0.0980 | 0.0960 |
| PGD | eps_2_255_iter_10_step_1_255 | resnet50 | 0.1240 | 0.4720 | 0.1240 | 0.1240 | 0.1240 | 0.1240 | 0.1240 | 0.1320 | 0.1240 | 0.1240 | 0.1240 | 0.1240 |
| PGD | eps_4_255_iter_10_step_1_255 | resnet50 | 0.1340 | 0.5000 | 0.1340 | 0.1340 | 0.1340 | 0.1340 | 0.1340 | 0.1280 | 0.1340 | 0.1340 | 0.1340 | 0.1280 |
| PGD | eps_8_255_iter_10_step_1_255 | resnet50 | 0.1140 | 0.5000 | 0.1140 | 0.1140 | 0.1140 | 0.1140 | 0.1140 | 0.1120 | 0.1140 | 0.1120 | 0.1140 | 0.1040 |

## Backdoor

`attack_success_rate`: share of non-target triggered images predicted as the target class; `clean_target_rate` is the same share on the clean images.

| eval_model_tag | target_class | patch_size | position | n | n_non_target | attack_success_rate | clean_target_rate | triggered_accuracy | clean_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | real | 4 | bottom_right | 1500 | 750 | 0.001333 | 0.001333 | 0.998667 | 0.998667 |
| resnet50_advtrain | real | 4 | bottom_right | 1500 | 750 | 0.001333 | 0.001333 | 0.998667 | 0.998667 |
| resnet50_augmix | real | 4 | bottom_right | 1500 | 750 | 0.001333 | 0.001333 | 0.998667 | 0.998667 |
| resnet50_backdoor_10 | real | 4 | bottom_right | 1500 | 750 | 0.989333 | 0.001333 | 0.505333 | 0.997333 |
| resnet50_backdoor_5 | real | 4 | bottom_right | 1500 | 750 | 0.926667 | 0.002667 | 0.536000 | 0.997333 |
| resnet50_gaussaug | real | 4 | bottom_right | 1500 | 750 | 0.001333 | 0.001333 | 0.997333 | 0.997333 |
| resnet50_labelflip_10 | real | 4 | bottom_right | 1500 | 750 | 0.014667 | 0.014667 | 0.977333 | 0.978000 |
| resnet50_labelflip_30 | real | 4 | bottom_right | 1500 | 750 | 0.161333 | 0.160000 | 0.860000 | 0.860667 |
| resnet50_sanitized_backdoor_10 | real | 4 | bottom_right | 1500 | 750 | 0.008000 | 0.008000 | 0.994667 | 0.994667 |
| resnet50_sanitized_backdoor_5 | real | 4 | bottom_right | 1500 | 750 | 0.861333 | 0.009333 | 0.568667 | 0.992000 |
| resnet50_sanitized_labelflip_10 | real | 4 | bottom_right | 1500 | 750 | 0.012000 | 0.012000 | 0.988667 | 0.988667 |
| resnet50_sanitized_labelflip_30 | real | 4 | bottom_right | 1500 | 750 | 0.113333 | 0.112000 | 0.908667 | 0.910000 |

## Data sanitization

Detection quality against the poisoning metadata (precision / recall of the suspects).

| method | rate_percent | feature_source | images | suspects | suspect_fraction | poisoned_images | precision | recall | detection_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| backdoor | 10.0 | checkpoint | 7000 | 705 | 0.1007 | 700 | 0.9801 | 0.9871 | 47.3 |
| backdoor | 5.0 | checkpoint | 7000 | 0 | 0.0000 | 350 |  | 0.0000 | 47.1 |
| label_flipping | 10.0 | imagenet | 7000 | 1500 | 0.2143 | 700 | 0.3387 | 0.7257 | 50.9 |
| label_flipping | 30.0 | imagenet | 7000 | 2846 | 0.4066 | 2100 | 0.4543 | 0.6157 | 51.0 |

### Sanitized model vs the poisoned model it was cleaned from

| poisoned_model | sanitized_model | clean_accuracy_poisoned | clean_accuracy_sanitized | clean_f1_poisoned | clean_f1_sanitized | backdoor_asr_poisoned | backdoor_asr_sanitized | clean_target_rate_poisoned | clean_target_rate_sanitized | detection_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50_backdoor_10 | resnet50_sanitized_backdoor_10 | 0.9980 | 0.9920 | 0.9980 | 0.9920 | 0.9893 | 0.0080 | 0.0013 | 0.0080 | 47.3000 |
| resnet50_backdoor_5 | resnet50_sanitized_backdoor_5 | 0.9980 | 0.9920 | 0.9980 | 0.9920 | 0.9267 | 0.8613 | 0.0027 | 0.0093 | 47.1000 |
| resnet50_labelflip_10 | resnet50_sanitized_labelflip_10 | 0.9840 | 0.9960 | 0.9839 | 0.9960 | 0.0147 | 0.0120 | 0.0147 | 0.0120 | 50.9000 |
| resnet50_labelflip_30 | resnet50_sanitized_labelflip_30 | 0.8780 | 0.9100 | 0.8787 | 0.9119 | 0.1613 | 0.1133 | 0.1600 | 0.1120 | 51.0000 |

## Summary

| model_tag | clean_accuracy | mean_corruption_accuracy | mean_self_adversarial_accuracy | mean_transfer_adversarial_accuracy | backdoor_asr | backdoor_clean_target_rate | mean_self_attack_success_rate | mean_blackbox_success_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 1.0000 | 0.8350 | 0.1053 |  | 0.0013 | 0.0013 | 0.8947 |  |
| resnet50_advtrain | 1.0000 | 0.7750 |  | 0.4965 | 0.0013 | 0.0013 |  |  |
| resnet50_augmix | 0.9980 | 0.8879 |  | 0.1068 | 0.0013 | 0.0013 |  |  |
| resnet50_backdoor_10 | 0.9980 | 0.7979 |  | 0.1313 | 0.9893 | 0.0013 |  |  |
| resnet50_backdoor_5 | 0.9980 | 0.8389 |  | 0.1223 | 0.9267 | 0.0027 |  |  |
| resnet50_gaussaug | 0.9960 | 0.8665 |  | 0.1048 | 0.0013 | 0.0013 |  |  |
| resnet50_labelflip_10 | 0.9840 | 0.8622 |  | 0.1137 | 0.0147 | 0.0147 |  |  |
| resnet50_labelflip_30 | 0.8780 | 0.7916 |  | 0.1350 | 0.1613 | 0.1600 |  |  |
| resnet50_sanitized_backdoor_10 | 0.9920 | 0.8190 |  | 0.1107 | 0.0080 | 0.0080 |  |  |
| resnet50_sanitized_backdoor_5 | 0.9920 | 0.8169 |  | 0.1188 | 0.8613 | 0.0093 |  |  |
| resnet50_sanitized_labelflip_10 | 0.9960 | 0.8286 |  | 0.1115 | 0.0120 | 0.0120 |  |  |
| resnet50_sanitized_labelflip_30 | 0.9100 | 0.8044 |  | 0.1220 | 0.1133 | 0.1120 |  |  |

## Statistical analysis

Computed from the per-image predictions on the test images. Intervals are 95 % percentile bootstrap intervals (images resampled with replacement). Differences with the baseline are paired on the same images; `p` is an exact McNemar test, adjusted with Holm's method over all settings of a model. A model is only called better or worse than its baseline where the adjusted p-value is below 0.05.

### Clean accuracy and ROC-AUC

| model | n | accuracy | accuracy 95 % CI | ROC-AUC | ROC-AUC 95 % CI |
| --- | --- | --- | --- | --- | --- |
| resnet50 | 500 | 1.0000 | [1.0000, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| resnet50_advtrain | 500 | 1.0000 | [1.0000, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| resnet50_augmix | 500 | 0.9980 | [0.9940, 1.0000] | 0.9999 | [0.9996, 1.0000] |
| resnet50_backdoor_10 | 500 | 0.9980 | [0.9940, 1.0000] | 0.9999 | [0.9995, 1.0000] |
| resnet50_backdoor_5 | 500 | 0.9980 | [0.9940, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| resnet50_gaussaug | 500 | 0.9960 | [0.9900, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| resnet50_labelflip_10 | 500 | 0.9840 | [0.9720, 0.9940] | 0.9960 | [0.9919, 0.9994] |
| resnet50_labelflip_30 | 500 | 0.8780 | [0.8480, 0.9060] | 0.9517 | [0.9325, 0.9670] |
| resnet50_sanitized_backdoor_10 | 500 | 0.9920 | [0.9840, 0.9980] | 0.9999 | [0.9995, 1.0000] |
| resnet50_sanitized_backdoor_5 | 500 | 0.9920 | [0.9840, 0.9980] | 0.9997 | [0.9993, 1.0000] |
| resnet50_sanitized_labelflip_10 | 500 | 0.9960 | [0.9900, 1.0000] | 0.9999 | [0.9995, 1.0000] |
| resnet50_sanitized_labelflip_30 | 500 | 0.9100 | [0.8840, 0.9320] | 0.9707 | [0.9584, 0.9820] |

### Clean accuracy against the baseline

| model | baseline | accuracy | baseline accuracy | difference [95 % CI] | only model right | only baseline right | p (Holm) | significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50_advtrain | resnet50 | 1.000000 | 1.000000 | +0.0000 [+0.0000, +0.0000] | 0 | 0 | 1.000000 | no |
| resnet50_augmix | resnet50 | 0.998000 | 1.000000 | -0.0020 [-0.0060, +0.0000] | 0 | 1 | 1.000000 | no |
| resnet50_backdoor_10 | resnet50 | 0.998000 | 1.000000 | -0.0020 [-0.0060, +0.0000] | 0 | 1 | 1.000000 | no |
| resnet50_backdoor_5 | resnet50 | 0.998000 | 1.000000 | -0.0020 [-0.0060, +0.0000] | 0 | 1 | 1.000000 | no |
| resnet50_gaussaug | resnet50 | 0.996000 | 1.000000 | -0.0040 [-0.0100, +0.0000] | 0 | 2 | 1.000000 | no |
| resnet50_labelflip_10 | resnet50 | 0.984000 | 1.000000 | -0.0160 [-0.0280, -0.0060] | 0 | 8 | 0.070312 | no |
| resnet50_labelflip_30 | resnet50 | 0.878000 | 1.000000 | -0.1220 [-0.1520, -0.0940] | 0 | 61 | 0.000000 | yes |
| resnet50_sanitized_backdoor_10 | resnet50 | 0.992000 | 1.000000 | -0.0080 [-0.0160, -0.0020] | 0 | 4 | 1.000000 | no |
| resnet50_sanitized_backdoor_5 | resnet50 | 0.992000 | 1.000000 | -0.0080 [-0.0160, -0.0020] | 0 | 4 | 0.625000 | no |
| resnet50_sanitized_labelflip_10 | resnet50 | 0.996000 | 1.000000 | -0.0040 [-0.0100, +0.0000] | 0 | 2 | 1.000000 | no |
| resnet50_sanitized_labelflip_30 | resnet50 | 0.910000 | 1.000000 | -0.0900 [-0.1160, -0.0660] | 0 | 45 | 0.000000 | yes |

### Over all settings (corruptions, attacks, clean)

| model | baseline | settings compared | significantly better | significantly worse | not significant |
| --- | --- | --- | --- | --- | --- |
| resnet50_advtrain | resnet50 | 28 | 1 | 5 | 22 |
| resnet50_augmix | resnet50 | 28 | 10 | 0 | 18 |
| resnet50_backdoor_10 | resnet50 | 28 | 1 | 9 | 18 |
| resnet50_backdoor_5 | resnet50 | 28 | 7 | 7 | 14 |
| resnet50_gaussaug | resnet50 | 28 | 12 | 2 | 14 |
| resnet50_labelflip_10 | resnet50 | 28 | 7 | 12 | 9 |
| resnet50_labelflip_30 | resnet50 | 28 | 8 | 17 | 3 |
| resnet50_sanitized_backdoor_10 | resnet50 | 28 | 3 | 9 | 16 |
| resnet50_sanitized_backdoor_5 | resnet50 | 28 | 5 | 9 | 14 |
| resnet50_sanitized_labelflip_10 | resnet50 | 28 | 1 | 3 | 24 |
| resnet50_sanitized_labelflip_30 | resnet50 | 28 | 5 | 17 | 6 |

Full tables: `significance_vs_baseline.csv` and `confidence_intervals.csv`.

## Figures

![adversarial_accuracy.png](adversarial_accuracy.png)

![backdoor_asr.png](backdoor_asr.png)

![clean_accuracy_ci.png](clean_accuracy_ci.png)

![confusion_matrices.png](confusion_matrices.png)

![corruption_accuracy.png](corruption_accuracy.png)

![summary.png](summary.png)

![transferability_BIM.png](transferability_BIM.png)

![transferability_FGSM.png](transferability_FGSM.png)

![transferability_MI_FGSM.png](transferability_MI_FGSM.png)

![transferability_PGD.png](transferability_PGD.png)

## Reproducibility

Seeds, hyperparameters and defenses of every training run are stored in the `config` of its `metrics.json` and in `Models/<run>/config.yaml`; generated datasets carry their seed and settings in `metadata.csv`; the raw dataset integrity is checked with `python -m src.evaluation.verify_datasets --raw-manifest check`.
