# Configuration files

These TOML files serve different components and are not competing app-wide configurations. Keep their sections separate: the loaders validate different schemas, and recorded runs retain hashes of the original files.

| File | Used for |
| --- | --- |
| [paths.toml](paths.toml) | Shared repository-relative data, cache, model and generated-output paths. |
| [recognition.toml](recognition.toml) | Current gallery naming rules: minimum score 0.69 and margin 0.10. The selected pair threshold is bound separately to the deployed model. |
| [face-classification.toml](face-classification.toml) | Classification-based face training. |
| [face-metric.toml](face-metric.toml) | Metric-learning face training with P×K batches and triplet margin. |
| [emotion.toml](emotion.toml) | Historical 48×48, one-channel aggregate-expression loader. Not the deployed Sad/Happy/Neutral model. |
| [emotion-training.toml](emotion-training.toml) | Historical small-CNN training; includes the historical loader config above. |

The final Emotion model uses [its recorded training configuration](../evidence/emotion/final/training-config.json), [inference configuration](../evidence/emotion/final/config.json) and checkpoint-bound [runtime contracts](../src/facial_attendance/emotion/model_contracts.py). See [the final guide](../docs/emotion-finalized.md). Do not copy the historical 48×48 preprocessing into the final 224×224 ResNet route.

The root [pyproject.toml](../pyproject.toml) configures packaging, Python support and linting; it is not an inference configuration. The [liveness release inventory](liveness-release.json) records file checksums; it is not a second source of training parameters. Historical hashes remain attributed to their original runs.
