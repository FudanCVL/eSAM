"""Readers for the public image and video benchmark layouts."""

import json
import pickle

import numpy as np
from PIL import Image
from pycocotools import mask as coco


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def matches_split(actual, split):
    if split in ("testA", "testB", "testC"):
        return split[-1] in actual
    if split == "test":
        return "test" in actual
    return actual == split


def resize_mask(mask, shape):
    if mask.shape == shape:
        return mask
    return np.asarray(
        Image.fromarray(mask).resize(shape[::-1], Image.Resampling.NEAREST)
    )


def ris(root, dataset, split):
    generalized = dataset == "grefcoco"
    folder = root / ("grefs" if generalized else dataset)
    data = json.loads((folder / "instances.json").read_text())
    images = {row["id"]: row for row in data["images"]}
    annotations = {row["id"]: row for row in data["annotations"]}
    if generalized:
        refs = json.loads((folder / "grefs(unc).json").read_text())
    else:
        source = "umd" if dataset == "refcocog" else "unc"
        # Only load trusted REFER annotations.
        with (folder / f"refs({source}).p").open("rb") as stream:
            refs = pickle.load(stream)
        refs = {ref["ref_id"]: ref for ref in refs}.values()
    for ref in refs:
        if generalized:
            if ref["split"] != split:
                continue
            ids = [] if ref.get("no_target") else ref.get("ann_id", [])
            if not isinstance(ids, list):
                ids = [ids]
            segments = [
                annotations[idx].get("segmentation")
                for idx in ids
                if idx != -1 and idx in annotations
            ]
        else:
            if not matches_split(ref["split"], split):
                continue
            segments = [annotations[ref["ann_id"]]["segmentation"]]
        info = images[ref["image_id"]]
        path = root / "images/train2014" / info["file_name"]
        shape = int(info["height"]), int(info["width"])
        target = np.zeros(shape, dtype=bool)
        for seg in segments:
            if isinstance(seg, list) and seg:
                rle = coco.merge(coco.frPyObjects(seg, *shape))
            elif isinstance(seg, dict) and "counts" in seg:
                rle = (
                    coco.frPyObjects(seg, *shape)
                    if isinstance(seg["counts"], list)
                    else seg
                )
            elif generalized:
                continue
            else:
                raise ValueError(f"Invalid segmentation for {path}")
            mask = coco.decode(rle).astype(bool)
            target |= resize_mask(mask, shape) if generalized else mask
        for sentence in ref["sentences"]:
            text = sentence["sent"].strip()
            if text:
                yield read_image(path), text, target


def davis(root, annotator):
    videos = (root / "ImageSets/2017/val.txt").read_text().split()
    path = root / "davis_text_annotations" / f"Davis17_{annotator}.txt"
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        video, idx, text = line.split(maxsplit=2)
        if video in videos:
            paths = sorted((root / "JPEGImages/480p" / video).glob("*.jpg"))
            masks = root / "Annotations/480p" / video
            yield (
                " ".join(text.split()).strip('"'),
                paths,
                davis_masks(paths, masks, int(idx)),
            )


def davis_masks(paths, folder, idx):
    for path in paths:
        yield np.array(Image.open(folder / path.with_suffix(".png").name)) == idx


def video_masks(folder, frames, tracks):
    for i, frame in enumerate(frames):
        if tracks is None:
            path = folder / f"{frame}.png"
            yield np.array(Image.open(path)) > 0 if path.exists() else None
        else:
            # A missing annotation is distinct from an annotated empty mask.
            target = None
            for track in tracks:
                if track is None or i >= len(track) or track[i] is None:
                    continue
                rle = track[i]
                if isinstance(rle["counts"], list):
                    rle = coco.frPyObjects(rle, *rle["size"])
                mask = coco.decode(rle).astype(bool)
                target = mask if target is None else np.logical_or(target, mask)
            yield target


def rvos(root, dataset, annotator="annot1"):
    if dataset == "refdavis":
        yield from davis(root, annotator)
        return
    if dataset == "mevis":
        base = root / "valid"
        meta = base / "meta_expressions.json"
        masks = json.loads((base / "mask_dict.json").read_text())
    else:
        base = root / "valid"
        meta = root / "meta_expressions/valid/meta_expressions.json"
        masks = None
    for name, video in json.loads(meta.read_text())["videos"].items():
        frames = video["frames"]
        paths = [base / "JPEGImages" / name / f"{f}.jpg" for f in frames]
        for idx, exp in video["expressions"].items():
            folder = base / "Annotations" / name / idx
            tracks = None
            if masks is not None:
                tracks = [masks.get(str(key)) for key in exp["anno_id"]]
            elif not folder.is_dir():
                raise FileNotFoundError(folder)
            yield exp["exp"], paths, video_masks(folder, frames, tracks)
