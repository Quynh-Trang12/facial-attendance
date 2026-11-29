# Emotion cleaning pilot

## Results and evidence

The local cleaner uses frozen ImageNet-pretrained ResNet-18 features and logistic regression trained on 100 human decisions (64 Keep and 36 Exclude). Its scores prioritize the review queue. Every exported exclusion comes from a saved human decision.

| Blind evaluation group | Reviewed | Confirmed exclusions | Exclusion yield |
| --- | ---: | ---: | ---: |
| Highest-ranked | 50 | 29 | 58% |
| Random | 100 | 14 | 14% |

The highest-ranked group yielded about **4.1 times as many confirmed exclusions per image reviewed**. The verified export applied **135 training exclusions** across the fitting pilot (36), blind evaluation (43), and subsequent ranked review (56). This reduced training from **12,903 to 12,768** images and the full dataset from **20,253 to 20,118** images. Validation and test membership and retained file hashes were verified. See the [class-by-split counts CSV](../reports/emotion/cleaner-class-counts.csv), copied from the verified export.

The export represents a partial cleaning pass. The evaluation measured review yield. Downstream emotion-recognition accuracy after cleaning remains unmeasured. Figure 4 of the individual report shows the ranked gallery.

This local audit prepares the human reference for comparing two AI screening rules. It uses the retained training rows in the geometry-v2 manifest. The default seed is 42. The pilot draws up to 50 previously flagged and 50 unflagged training images, then shuffles them together. Validation and test images are outside the pilot.

## Start the review

From the repository root in PowerShell, use the project Python environment with Pillow and Tkinter installed.

```powershell
$source = 'C:\LABS\facial-attendance-data\sad-happy-neutral-geometry-v2-20261121'
$session = 'artifacts/emotion-cleaning-pilot/review.sqlite'
python scripts/emotion_cleaning_pilot.py prepare --source $source --session $session
python scripts/emotion_cleaning_pilot.py review --source $source --session $session --reviewer 'your-name'
python scripts/emotion_cleaning_pilot.py summary --source $source --session $session
```

Use the same database and seed when reopening the gallery. The Pending queue resumes at the first image without a saved decision. Use the Unsure queue to revisit uncertain decisions. Undo reverses the last active decision and keeps both actions in the database. Keep the database under the ignored artifacts folder.

## Decide what is usable

- **Keep** an ordinary tight crop, slight head turn, or image whose expression alone is ambiguous.
- **Exclude** a non-human face, cartoon or stylized image, text/icon/blank image, severe crop, extreme side profile, severe blur, substantial occlusion, multiple faces, or unreadable image. Pick the closest reason.
- **Unsure** if you cannot confidently judge image suitability.

The gallery hides the class, path folders, prior flags, and sampling group by default. Leave the full path hidden during the audit. The local preparation verifies source file hashes and records decode status, constant images, and exact grayscale-pixel duplicate groups within the sample. These checks leave human decisions pending.

The sample deliberately includes previously flagged images. Read the summary by sampling group. The local pilot makes no API calls and writes no revised training dataset.

## Local suitability model

Use the project Python environment with PyTorch, torchvision, and scikit-learn. From the repository root, run:

```powershell
$pilot = 'artifacts/emotion-cleaning-pilot'
python scripts/emotion_suitability.py --weights "$pilot/resnet18-f37072fd.pth" --classifier "$pilot/suitability-classifier-v1.json" --train-snapshot "$pilot/suitability-training-v1.json"
python scripts/emotion_suitability.py --weights "$pilot/resnet18-f37072fd.pth" --classifier "$pilot/suitability-classifier-v1.json" --score-image 'path/to/image.jpg'
```

Training verifies the snapshot's source manifest and image hashes, then fits logistic regression to frozen ImageNet ResNet-18 features. The training command requires a new classifier filename. The score is for review prioritization. The enriched training sample makes it unsuitable as an estimate of the probability that a random training image should be excluded.

## Blind evaluation

Use a separate database for the blind evaluation. The build command scores the retained training pool after excluding the fitting images and exact matches to them by file or grayscale pixels. It records the model and training snapshot checksums. A seeded random 100 and the top-ranked 50 are shuffled together. An image selected in both groups appears once in the gallery and belongs to both groups for reporting.

```powershell
$source = 'C:\LABS\facial-attendance-data\sad-happy-neutral-geometry-v2-20261121'
$pilot = 'artifacts/emotion-cleaning-pilot'
python scripts/emotion_suitability_evaluation.py build --source $source --session "$pilot/suitability-evaluation-v1.sqlite" --snapshot "$pilot/suitability-training-v1.json" --weights "$pilot/resnet18-f37072fd.pth" --classifier "$pilot/suitability-classifier-v1.json"
py scripts/emotion_suitability_evaluation.py review --session "$pilot/suitability-evaluation-v1.sqlite"
```

Review using the same rubric and keep the full path hidden. The gallery hides scores and sampling group. Decisions save immediately and the same review command resumes the session.

### Evaluation v1 results

The blind review covered 150 distinct images from 12,803 eligible training images. The 100 fitting images and their exact matches were outside the evaluation pool. The two evaluation groups did not overlap.

| Group | Keep | Exclude | Unsure | Confirmed exclusion rate |
| --- | ---: | ---: | ---: | ---: |
| Top 50 | 21 | 29 | 0 | 58% |
| Random 100 | 84 | 14 | 2 | 14% |

The highest-ranked group yielded about 4.1 times as many confirmed exclusions per image reviewed as the random group. The two Unsure judgments remain visible in the random denominator. Review events span about 8 minutes 30 seconds, measured from the first to the last saved event. The elapsed time does not establish a speed difference between ranked and random review.

Cartoons or stylized images accounted for 22 of the 29 top-ranked exclusions. The random group surfaced 14 exclusions, including three cases of substantial occlusion and one severe crop. Use the score to order the queue. Automatic removal of the top 50 would have discarded 21 images the reviewer kept. This measures review yield on training images. It provides no evidence of an improvement in emotion-recognition accuracy.

## Ranked training review

Run `prepare` once after completing blind evaluation. It creates a separate ranked session and carries forward all 150 evaluation decisions with their history. The initial fitting decisions stay in the original pilot database.

```powershell
$pilot = 'artifacts/emotion-cleaning-pilot'
py scripts/emotion_ranked_review.py prepare --evaluation "$pilot/suitability-evaluation-v1.sqlite" --session "$pilot/suitability-ranked-review-v1.sqlite"
py scripts/emotion_ranked_review.py review --session "$pilot/suitability-ranked-review-v1.sqlite"
```

The Pending queue opens at the highest-scoring unreviewed image. The Unsure queue lets you revisit uncertain cases. The small and enlarged previews show the same image. Exclusion requires a reason. Decisions save immediately, and Undo reverses the last decision made in the ranked session. Reopen with the review command to resume. Scores determine review order and every exclusion is a human decision.

## Export a reviewed dataset version

Close the review gallery to fix the set of decisions you want to export. Use a new output folder for each revision.

```powershell
$source = 'C:\LABS\facial-attendance-data\sad-happy-neutral-geometry-v2-20261121'
$pilot = 'artifacts/emotion-cleaning-pilot'
py scripts/emotion_cleaning_export.py --source $source --pilot "$pilot/review.sqlite" --ranked "$pilot/suitability-ranked-review-v1.sqlite" --classifier "$pilot/suitability-classifier-v1.json" --output "$pilot/geometry-v2-human-reviewed-v1"
```

The export omits confirmed training exclusions and carries forward Keep, Unsure, and Unreviewed images with their original label and split. It verifies parent hashes, verifies every copied file, and compares exact file and decoded grayscale pixel hashes across splits before and after. The manifest, decision history, class counts, duplicate report, and cleaning summary are beside the images.

This is a partial review and a separate dataset version. The finalized emotion evaluation script is pinned to the parent manifest. The export leaves validation and test membership and bytes unchanged. The test split was previously examined, so this cleaning audit provides no fresh held-out accuracy evidence.
