# Project at a glance

The project implements a webcam-based attendance system with three trained model modules.

| Component | Completed work | Details |
| --- | --- | --- |
| Face verification | Trained classification-based and metric-learning CNNs; compared both using cosine and Euclidean ROC/AUC on 8,805 supplied trials; bundled the selected metric model. | [Models](face-models.md), [results](../evidence/FAC-05/README.md) |
| Anti-spoofing | Trained and compared four configurations; selected AENet-Full; evaluated public-test images and recorded live, print and screen trials. | [Training and results](liveness-training-and-evaluation.md) |
| Facial-expression recognition | Fine-tuned ResNet-18 for Sad, Happy and Neutral; selected and tested the final checkpoint; integrated expression display. | [Final model and results](emotion-finalized.md) |
| Webcam interface and registration | Integrated all three modules; implemented Standard/Developer modes, unknown-person handling and new-person registration. | [App walkthrough](attendance-demo.md) |
| Attendance recording | Implemented same-capture identity/liveness checks, temporal verification and duplicate-protected SQLite recording in isolated test mode. | [Attendance workflow](attendance-demo.md#how-verification-works) |
| Reproduction and verification | Supplied inference checkpoints, notebooks, setup guides, automated checks and recorded evidence. | [Setup](setup.md), [evidence](../evidence/README.md) |

**Verification status:** Model evaluations are recorded. Physical app checks are partial; comprehensive testing of the latest workflow and independent acceptance remain pending. See [app verification](attendance-demo.md#verification).

<a id="separate-submission-deliverables"></a>

The group report, demonstration video and individual submissions are separate deliverables. This page summarizes repository completion only. [Documentation index](README.md).
