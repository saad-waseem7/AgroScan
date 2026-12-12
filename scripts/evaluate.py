"""Measure the classifier and leaf filter on a folder of labelled images.

Usage: python scripts/evaluate.py DATASET_DIR [--per-class N] [--seed S]

DATASET_DIR holds one folder per class, named as in CLASS_NAMES. The figures are
only a held-out estimate if the images were never used in training.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core.inference import CLASS_NAMES, CONFIDENCE_THRESHOLD, load_predictor
from core.vision import (
    MODEL_SIDE,
    InvalidImageError,
    check_leaf,
    load_image,
    to_model_input,
)

BATCH_SIZE = 64


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    samples: list[tuple[Path, int]] = []
    for label, name in enumerate(CLASS_NAMES):
        files = sorted(p for p in (args.dataset / name).glob("*") if p.is_file())
        samples += [(p, label) for p in rng.sample(files, min(args.per_class, len(files)))]
    if not samples:
        parser.error("No class folders with images found.")

    predict = load_predictor()
    labels: list[int] = []
    scores: list[np.ndarray] = []
    nearest_scores: list[np.ndarray] = []
    batch: list[np.ndarray] = []
    nearest_batch: list[np.ndarray] = []
    accepted_images: list[bool] = []
    skipped = 0
    for index, (path, label) in enumerate(samples):
        try:
            image = load_image(path)
        except InvalidImageError:
            skipped += 1
        else:
            accepted_images.append(check_leaf(image).accepted)
            batch.append(to_model_input(image)[0])
            nearest = cv2.resize(image, (MODEL_SIDE, MODEL_SIDE), interpolation=cv2.INTER_NEAREST)
            nearest_batch.append(nearest.astype(np.float32))
            labels.append(label)
        if batch and (len(batch) == BATCH_SIZE or index == len(samples) - 1):
            scores.append(predict(np.stack(batch)))
            nearest_scores.append(predict(np.stack(nearest_batch)))
            batch.clear()
            nearest_batch.clear()

    if not labels:
        parser.error("None of the images could be read.")
    output = np.concatenate(scores)
    truth = np.array(labels)
    correct = output.argmax(axis=1) == truth
    confident = output.max(axis=1) >= CONFIDENCE_THRESHOLD
    accepted = np.asarray(accepted_images, dtype=bool)
    accepted_confident = accepted & confident

    print(f"images evaluated:                {len(truth)} (unreadable: {skipped})")
    print(f"classes present:                 {len(set(labels))} of {len(CLASS_NAMES)}")
    print(f"classifier accuracy, before gate: {correct.mean():.4f}")
    nearest_accuracy = (np.concatenate(nearest_scores).argmax(axis=1) == truth).mean()
    print(f"nearest-resize accuracy:         {nearest_accuracy:.4f} (comparison only)")
    print(f"leaf filter accepted:            {accepted.mean():.4f}")
    print(f"leaf filter rejected:            {(~accepted).mean():.4f}")
    if accepted.any():
        print(f"classifier accuracy, accepted:   {correct[accepted].mean():.4f}")
        print(f"score coverage, accepted:        {(confident & accepted).sum() / accepted.sum():.4f}")
    if accepted_confident.any():
        print(f"accuracy, accepted and covered:  {correct[accepted_confident].mean():.4f}")
    per_class = sorted(
        (float(correct[truth == c].mean()), CLASS_NAMES[c]) for c in sorted(set(labels))
    )
    print("weakest classes:")
    for accuracy, name in per_class[:5]:
        print(f"  {accuracy:.2f}  {name}")


if __name__ == "__main__":
    main()
