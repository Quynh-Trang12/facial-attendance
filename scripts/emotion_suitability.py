"""Train and score a local image-suitability model."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
PREPROCESS = {"size": [224, 224], "mode": "grayscale repeated to RGB", "resize": "bilinear",
              "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
TRANSFORM = Compose([Resize(PREPROCESS["size"]), ToTensor(),
                     Normalize(PREPROCESS["mean"], PREPROCESS["std"])])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoder(weights):
    data = weights.read_bytes()
    if sha(data) != WEIGHTS_SHA256:
        raise ValueError("Pretrained weight checksum mismatch.")
    model = resnet18()
    model.load_state_dict(torch.load(BytesIO(data), weights_only=True, map_location="cpu"))
    model.fc = torch.nn.Identity()
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def features(model, images):
    inputs = []
    for data in images:
        with Image.open(BytesIO(data)) as image:
            inputs.append(TRANSFORM(image.convert("L").convert("RGB")))
    return model(torch.stack(inputs)).numpy().astype(np.float64)


def predict(features, classifier):
    logits = features @ np.asarray(classifier["coefficients"]) + classifier["intercept"]
    return 1 / (1 + np.exp(-np.clip(logits, -700, 700)))


def load_classifier(path):
    classifier = json.loads(path.read_text(encoding="utf-8"))
    if (classifier["version"] != 1 or classifier["weights_sha256"] != WEIGHTS_SHA256
            or classifier["preprocessing"] != PREPROCESS
            or len(classifier["coefficients"]) != 512):
        raise ValueError("Incompatible suitability model.")
    return classifier


def train(weights, snapshot, output):
    from sklearn import __version__ as sklearn_version
    from sklearn.linear_model import LogisticRegression
    from torchvision import __version__ as torchvision_version

    raw_snapshot = snapshot.read_bytes()
    record = json.loads(raw_snapshot)
    root = Path(record["session"]["root"]).resolve()
    if output.resolve().is_relative_to(root):
        raise ValueError("Store the classifier outside the source dataset.")
    if sha((root / "manifest.csv").read_bytes()) != record["session"]["manifest_sha256"]:
        raise ValueError("Source manifest checksum mismatch.")
    rows = record["training_rows"]
    if (len(rows) != 100 or len({row["path"] for row in rows}) != 100
            or {row["decision"] for row in rows} != {"Keep", "Exclude"}):
        raise ValueError("Expected 100 unique images with Keep or Exclude decisions.")
    model = encoder(weights)
    batches = []
    for start in range(0, len(rows), 16):
        images = []
        for row in rows[start:start + 16]:
            image = (root / row["path"]).resolve()
            if not image.is_relative_to(root) or Path(row["path"]).parts[0] != "train":
                raise ValueError(f"Invalid training path for {row['pilot_id']}")
            data = image.read_bytes()
            if sha(data) != row["file_sha256"]:
                raise ValueError(f"Source image checksum mismatch for {row['pilot_id']}")
            images.append(data)
        batches.append(features(model, images))
    matrix = np.vstack(batches)
    labels = np.array([row["decision"] == "Exclude" for row in rows])
    estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    estimator.fit(matrix, labels)
    classifier = {
        "version": 1, "weights_sha256": WEIGHTS_SHA256, "preprocessing": PREPROCESS,
        "snapshot_sha256": sha(raw_snapshot), "source_manifest_sha256": record["session"]["manifest_sha256"],
        "training_counts": {"keep": int((~labels).sum()), "exclude": int(labels.sum())},
        "estimator": {"type": "logistic_regression", "C": 1.0, "solver": "lbfgs", "max_iter": 1000},
        "versions": {"torch": torch.__version__, "torchvision": torchvision_version, "sklearn": sklearn_version},
        "coefficients": estimator.coef_[0].tolist(), "intercept": float(estimator.intercept_[0]),
    }
    if not np.allclose(predict(matrix, classifier), estimator.predict_proba(matrix)[:, 1],
                       rtol=0, atol=1e-12):
        raise ValueError("Export disagrees with the fitted classifier.")
    with output.open("x", encoding="utf-8") as handle:
        json.dump(classifier, handle, indent=2)
    maximum_error = float(np.max(np.abs(predict(matrix, load_classifier(output))
                                       - estimator.predict_proba(matrix)[:, 1])))
    if maximum_error > 1e-12:
        raise ValueError("Reloaded classifier changed the scores.")
    print(json.dumps({"feature_shape": matrix.shape, "training_counts": classifier["training_counts"],
                      "reload_max_score_difference": maximum_error, "model": str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--train-snapshot", type=Path)
    inputs.add_argument("--score-image", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train_snapshot:
        train(args.weights, args.train_snapshot, args.classifier)
    else:
        classifier = load_classifier(args.classifier)
        matrix = features(encoder(args.weights), [args.score_image.read_bytes()])
        print(json.dumps({"exclude_score": float(predict(matrix, classifier)[0])}))


if __name__ == "__main__":
    main()
