"""Prompt a single frame, then track with the unmodified native video predictor."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .core import HeadNoun, Prior, edit


def candidates(outputs):
    masks = outputs.get("out_binary_masks")
    if masks is None or not len(masks):
        return []
    return (
        np.asarray(masks, dtype=bool).reshape(-1, *masks.shape[-2:])
        if isinstance(masks, np.ndarray)
        else [np.asarray(m, dtype=bool).squeeze() for m in masks]
    )


def extract(outputs, index, shape):
    masks = candidates(outputs)
    if not len(masks):
        return np.zeros(shape, dtype=bool)
    if index is None or index >= len(masks):
        return np.any(masks, axis=0)
    return masks[index]


def agreement(mask, heat):
    if not mask.any():
        return 0.0
    if heat.shape != mask.shape:
        heat = np.asarray(
            Image.fromarray(heat).resize(mask.shape[::-1], Image.Resampling.BILINEAR)
        )
    return float(heat[mask].mean())


def best(masks, heat):
    if len(masks) <= 1:
        return None
    return max(
        range(len(masks)),
        key=lambda i: agreement(masks[i], heat) if masks[i].any() else -1,
    )


def iou(a, b):
    if a.shape != b.shape:
        b = np.asarray(
            Image.fromarray(b).resize(a.shape[::-1], Image.Resampling.NEAREST)
        )
    return (a & b).sum() / max((a | b).sum(), 1)


def consensus_anchor(probes, shape):
    """Greedily link detections, rank by persistence, then by mean prior response."""
    first, masks, heat = probes[0]
    initial = masks[best(masks, heat) or 0]
    tracks = [[(0, j)] for j in range(len(masks))]
    for k, (_, current, _) in enumerate(probes[1:], start=1):
        available = list(range(len(current)))
        for track in tracks:
            p, j = track[-1]
            if p != k - 1 or not available:
                continue
            prev = probes[p][1][j]
            score, idx = max(
                ((iou(prev, current[t]), t) for t in available),
                key=lambda pair: pair[0],
            )
            if score > 0.1:
                track.append((k, idx))
                available.remove(idx)
        tracks.extend([(k, j)] for j in available)

    def rank(track):
        responses = [
            agreement(probes[k][1][j], probes[k][2])
            for k, j in track
            if probes[k][1][j].any()
        ]
        return len(track), np.mean(responses) if responses else 0

    if len({len(track) for track in tracks}) == 1:
        return first, initial
    winner = max(tracks, key=rank)
    k, j = max(winner, key=lambda pair: probes[pair[0]][1][pair[1]].sum())
    anchor = probes[k][1][j]
    if anchor.shape != shape:
        anchor = np.asarray(
            Image.fromarray(anchor).resize(shape[::-1], Image.Resampling.NEAREST)
        )
    if anchor.sum() < 0.3 * initial.sum():
        return first, initial
    return probes[k][0], anchor


class VideoSegmenter:
    def __init__(self, checkpoint, prior="CIDAS/clipseg-rd64-refined"):
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor

        self.predictor = Sam3VideoPredictor(checkpoint_path=str(checkpoint))
        self.prior = Prior(prior)
        self.noun = HeadNoun()

    @contextmanager
    def _prompt(self, folder, frame, text, heat):
        sid = self.predictor.start_session(str(folder))["session_id"]
        try:
            with edit(self.predictor.model.detector, text, heat):
                result = self.predictor.add_prompt(sid, frame_idx=frame, text=text)
            yield sid, result["outputs"]
        finally:
            self.predictor.close_session(sid)

    def _track(self, paths, frame, text, heat, shape, anchor=None):
        with self._prompt(paths[0].parent, frame, text, heat) as (sid, outputs):
            masks = candidates(outputs)
            if anchor is None:
                index = best(masks, heat)
            else:
                index = max(
                    range(len(masks)), key=lambda j: iou(anchor, masks[j]), default=None
                )
            result = {frame: extract(outputs, index, shape)}
            for direction in ["forward", "backward"] if frame else ["forward"]:
                for item in self.predictor.propagate_in_video(
                    sid, direction, frame, len(paths)
                ):
                    i = item["frame_index"]
                    if direction == "forward" or i not in result:
                        result[i] = extract(item["outputs"], index, shape)
        return result

    @torch.inference_mode()
    def predict(self, frames, text, *, consensus=True):
        """Return masks keyed by frame index for one ordered JPEG directory."""
        paths = [Path(p) for p in frames]
        if not paths or not text.strip():
            raise ValueError("Expected a non-empty frame sequence and expression")
        image = Image.open(paths[0]).convert("RGB")
        shape = image.size[::-1]
        heat = self.prior(image, text)
        result = self._track(paths, 0, text, heat, shape)
        if result[0].any():
            return result
        head = self.noun(text)
        if head != text:
            result.update(self._track(paths, 0, head, heat, shape))
        if result[0].any() or not consensus:
            return result

        probes = []
        for k in range(min(3, len(paths))):
            i = k * len(paths) // min(3, len(paths))
            prior = self.prior(Image.open(paths[i]).convert("RGB"), text)
            with self._prompt(paths[0].parent, i, text, prior) as (_, outputs):
                masks = candidates(outputs)
                if len(masks):
                    probes.append((i, masks, prior))
        if not probes:
            if head == text:
                return {}
            return self._track(paths, 0, head, np.zeros_like(heat), shape)
        frame, anchor = consensus_anchor(probes, shape)
        prior = next(h for i, _, h in probes if i == frame)
        result = self._track(paths, frame, text, prior, shape, anchor)
        if not result[frame].any() and head != text:
            result.update(self._track(paths, 0, head, prior, shape))
        return result
