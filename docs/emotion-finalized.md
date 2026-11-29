# Facial-expression recognition

Owner: Dung. **Completed:** dataset preparation, model fine-tuning, validation-based checkpoint selection, held-out evaluation, inference packaging and shared-app integration. Independent review and comprehensive multi-user webcam evaluation remain pending. This document describes the final Sad/Happy/Neutral model included in `release/submission`.

## Dataset and labels

[FER2013](https://www.kaggle.com/datasets/msambare/fer2013) contains 35,887 grayscale images at 48 × 48 pixels across seven expressions. This module retains Sad, Happy and Neutral to provide a simple expression display for attendance. Model IDs are **Sad = 0, Happy = 1, Neutral = 2**. The other four classes are excluded; retained images keep their original annotations without manual relabeling.

Preparation checked image integrity and decoded-pixel hashes, removed exact duplicate copies and training–test overlap, and excluded duplicate groups with conflicting labels. Validation was selected from the remaining training images with a 20% per-source-class fraction and seed 42. A later visual geometry review excluded 179 severe crops and 284 extreme profiles. Class labels, split membership and model predictions were hidden during screening; slight turns and ordinary tight crops were retained. Decisions were saved in manifests, and retained images kept their original bytes and split membership. This review does not guarantee that every remaining image or annotation is suitable.

Final dataset: `sad-happy-neutral-geometry-v2-20261121`.

| Split | Sad | Happy | Neutral | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 3,581 | 5,541 | 3,781 | 12,903 |
| Validation | 890 | 1,384 | 943 | 3,217 |
| Test | 1,186 | 1,749 | 1,198 | 4,133 |

The [dataset record](../evidence/emotion/final/dataset-info.json) documents counts, exclusions and hashes. Full manifests and images are external inputs. Source usage and redistribution remain subject to the dataset provider's terms.

## Training and selection

The model uses **ResNet-18 initialized with ImageNet1K_V1 weights**, followed by `Dropout(0.3)` and `Linear(512, 3)`. It was further trained for this task. The original architecture is described by [He et al.](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html); the initialization comes from [TorchVision](https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.resnet18.html).

Input preprocessing converts the face crop to grayscale repeated across three channels, resizes it to 224 × 224 using bilinear interpolation, scales values to [0, 1], and normalizes with ImageNet mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225]. Training alone applies horizontal flipping with probability 0.5. Integer target IDs follow the mapping above rather than alphabetical folder order.

Training uses **Adam**, **unweighted cross-entropy**, weight decay 0.0001 and seed 42. The classifier trains alone for three epochs at learning rate 0.001; the next seven epochs train layer4 at 0.0001 and the classifier at 0.0003. Earlier layers and BatchNorm running statistics remain frozen. Micro-batches contain 32 images, accumulated over eight batches for an effective batch size of 256; final partial groups use their actual sample count. No class weighting or oversampling is used. See the [recorded configuration](../evidence/emotion/final/training-config.json) and [training runner](../scripts/emotion_final/train.py).

Selection prioritizes the highest **validation Neutral F1**, with ties broken by higher macro F1, lower validation loss and earlier epoch. **Epoch 10** was selected and frozen before held-out testing. Reloading the checkpoint reproduced all 3,217 saved validation predictions before evaluation. The test set was excluded from optimization and checkpoint selection, but its images had undergone visual geometry screening.

## Results

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| Accuracy | 77.49% | 77.57% |
| Macro F1 | 75.08% | 75.20% |
| Neutral F1 | 69.97% | 70.34% |

Test F1 was 67.39% for Sad, 87.89% for Happy and 70.34% for Neutral. Sad had the lowest recall at 60.29%; 285 Sad images were predicted as Neutral, while 186 Neutral images were predicted as Sad. The [held-out report](../evidence/emotion/final/held-out-test.json) contains per-class precision, recall, F1, supports and the complete confusion matrix. [Validation results](../evidence/emotion/final/validation.json), [training history](../evidence/emotion/final/history.json), [learning curves](../evidence/emotion/final/validation-curves.png) and the [test confusion matrix](../evidence/emotion/final/test-confusion.png) preserve the recorded evidence.

These scores describe the quality-filtered three-class FER2013 subset. They do not measure the original seven-class benchmark or webcam accuracy. Remaining limitations include ambiguous annotations, unsuitable images, unequal class sizes, one final training seed and low-resolution source images. Identity and near-duplicate independence are not established. Cleaning changed validation membership, so historical before/after scores do not isolate its effect. The owner's informal single-user webcam trial was encouraging but is not a quantitative multi-user evaluation.

## Integration

The shared app loads the frozen checkpoint through [ResNetEmotionInference](../src/facial_attendance/emotion/resnet_inference.py). [Model contracts](../src/facial_attendance/emotion/model_contracts.py) fix the checkpoint identity, label order and three-second sampling interval. The host supplies a detected face crop; the classifier itself does not detect faces or validate pose, occlusion or liveness. Matching preprocessing, evaluation-mode inference and stale-result handling must be preserved. Expression output is supplementary information and never determines attendance eligibility or a person's actual feelings.

The [portable predictor](../src/facial_attendance/emotion/final/inference.py) supports `predict_rgb` and `predict_bgr`. Use an unsigned 8-bit face crop; preprocessing is handled internally. The [controller example](../src/facial_attendance/emotion/final/example_ui_integration.py) demonstrates asynchronous three-second sampling and rejection of stale outputs. No calibrated confidence threshold is defined. Current shared-app operation and physical verification are described in [the app guide](attendance-demo.md); [standalone verification](../evidence/emotion/final/verification.json) does not establish independent acceptance of the integrated system.

## Reproduction and evidence

Use the repository's Python 3.13 environment and run commands from the repository root. The selected inference checkpoint is bundled at [artifacts/models/emotion/best.pt](../artifacts/models/emotion/best.pt).

```sh
python scripts/check_emotion_final.py --checkpoint artifacts/models/emotion/best.pt
```

This checks checkpoint integrity and synthetic inference, not classification accuracy. To recalculate saved-model test performance, extract the exact dataset version and replace `PATH_TO_EXTRACTED_DATA` below. Choose a new output directory.

```sh
python scripts/emotion_final/evaluate.py --checkpoint artifacts/models/emotion/best.pt --data-root PATH_TO_EXTRACTED_DATA --split test --output artifacts/emotion-final-test-recheck
```

The evaluator verifies the dataset manifest, retained image hashes and frozen checkpoint before scoring; it does not train or select another model. Detailed predictions remain local. Reusing test results for future model development must be disclosed.

- [Data notebook](../notebooks/emotion_final_data.ipynb): recorded dataset counts, archive verification and loader examples.
- [Training notebook](../notebooks/emotion_final_training.ipynb): reproduction runner that creates a new run and requires the original sample manifest; publication did not rerun training.
- [Results notebook](../notebooks/emotion_final_results.ipynb): saved final training, validation and held-out outputs.
- [Dataset ZIP](https://drive.google.com/file/d/1Anse0tdcSrXPJdd1QP-voeYksrA-G3sv/view) and [original run records](https://drive.google.com/drive/folders/1Q-BDoMvHr3yFwm3ZDRmbxjIy13KbjnuP): external inputs; access depends on existing Drive permissions.

Checkpoint SHA-256: `0dcecbdbc7195bfb8cfd4529e0aa287d9b40c43da323311ad3803d687fcbfd24`.

Dataset ZIP SHA-256: `f94320ce10a3403722d4b693c0ca0f32786ad41f0683a31bc1a619790e3cd039`.

Dataset manifest SHA-256: `54ac9d2ea037dbb2d879acd9d960f11161bfc353b89f5ca8a0151f221d2ac4ec`.

The historical training configuration records `test_accessed=false` because it predates the separate held-out evaluation. The later test report records that evaluation and confirms the checkpoint bytes remained unchanged.
