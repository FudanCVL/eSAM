"""Evaluate the main eSAM configuration on a single benchmark split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from esam import ImageSegmenter
from esam.video import VideoSegmenter
from evaluation.datasets import resize_mask, ris, rvos
from evaluation.metrics import compute_f, compute_j

RIS = {
    "refcoco": ("val", "testA", "testB"),
    "refcoco+": ("val", "testA", "testB"),
    "refcocog": ("val", "test"),
    "grefcoco": ("val", "testA", "testB"),
}
RVOS = {"refdavis": "val", "refytvos": "valid", "mevis": "valid"}


def evaluate_images(args):
    model = ImageSegmenter(args.checkpoint, args.prior)
    generalized = args.dataset == "grefcoco"
    total_i = total_u = 0
    scores = []
    for image, text, target in tqdm(
        ris(args.root, args.dataset, args.split), unit="expr"
    ):
        pred = model.predict(image, text, generalized=generalized)
        if generalized:
            pred = resize_mask(pred, target.shape)
        intersection = np.count_nonzero(pred & target)
        union = np.count_nonzero(pred | target)
        total_i += intersection
        total_u += union
        scores.append(intersection / union if union else float(generalized))
    if not scores:
        raise ValueError("Empty split")
    return {
        "n": len(scores),
        "oIoU": 100 * total_i / total_u if total_u else 0.0,
        "mIoU": 100 * np.mean(scores),
    }


def evaluate_videos(args):
    model = VideoSegmenter(args.checkpoint, args.prior)
    scores = []
    for text, paths, targets in tqdm(rvos(args.root, args.dataset), unit="expr"):
        masks = model.predict(paths, text, consensus=args.dataset != "refdavis")
        frames = []
        for i, target in enumerate(targets):
            if target is None:
                continue
            pred = masks.get(i)
            if pred is None:
                pred = np.zeros_like(target, dtype=bool)
            else:
                pred = resize_mask(pred, target.shape)
            frames.append((compute_j(pred, target), compute_f(pred, target)))
        if not frames:
            if args.dataset == "mevis":
                continue
            raise ValueError(f"No annotations for {paths[0].parent} / {text}")
        scores.append(np.mean(frames, axis=0))
    if not scores:
        raise ValueError("Empty split")
    j, f = 100 * np.mean(scores, axis=0)
    return {"n": len(scores), "J": j, "F": f, "JF": (j + f) / 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*RIS, *RVOS])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", help="Defaults to the validation split")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prior", default="CIDAS/clipseg-rd64-refined")
    parser.add_argument("--output", type=Path, help="Optional metrics JSON path")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not args.root.is_dir():
        parser.error("Supply an existing SAM 3 checkpoint and dataset directory")
    splits = RIS[args.dataset] if args.dataset in RIS else (RVOS[args.dataset],)
    args.split = args.split or splits[0]
    if args.split not in splits:
        parser.error(f"Expected one of {splits} for {args.dataset}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA device is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    metrics = evaluate_images(args) if args.dataset in RIS else evaluate_videos(args)
    report = json.dumps(
        dict(dataset=args.dataset, split=args.split, **metrics), indent=2
    )
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
