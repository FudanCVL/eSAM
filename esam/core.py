"""The shared spatial prior, attention edit and noun retry."""

from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image


def resize_prior(heat):
    return np.asarray(
        Image.fromarray(heat.astype(np.float32)).resize(
            (72, 72), Image.Resampling.BILINEAR
        )
    )


class Prior:
    def __init__(self, source):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        self.processor = CLIPSegProcessor.from_pretrained(source)
        self.model = CLIPSegForImageSegmentation.from_pretrained(source).eval().cuda()

    @torch.inference_mode()
    def __call__(self, image, text):
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        ).to("cuda")
        heat = self.model(**inputs).logits.float().sigmoid().squeeze(0).cpu().numpy()
        return (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)


class HeadNoun:
    def __init__(self):
        import spacy

        self.nlp = spacy.load("en_core_web_sm")

    def __call__(self, text):
        doc = self.nlp(text.lower().strip())
        return next((word.text for word in doc if word.pos_ in {"NOUN", "PROPN"}), text)


@contextmanager
def edit(detector, text, heat):
    """Edit the second fusion layer only for the current prompt."""
    tokens = detector.backbone.language_backbone.tokenizer(text, context_length=32)[
        0
    ].tolist()
    length = tokens.index(0) if 0 in tokens else len(tokens)
    # Native SAM 3 has 32 text slots plus one auxiliary prompt slot.
    # Reproduce the original slice; SAM 3 masks padded positions.
    end = length + 1
    h = torch.tensor(
        resize_prior(heat), device=next(detector.parameters()).device
    ).reshape(-1)

    def intervene(module, args, kwargs):
        value = kwargs["value"].clone()
        if value.shape[1] != 33 or kwargs["query"].shape[1] != h.numel():
            raise ValueError(
                "Expected the native SAM 3 text-only prompt and 72 x 72 patch grid"
            )
        bias = h.new_zeros((h.numel(), 33))
        bias[:, 0] = -10.0 * h
        bias[:, 1:end] = 5.0 * h[:, None]
        kwargs["attn_mask"] = bias
        value[:, 0] *= 0.7
        value[:, 1:end] *= 1.5
        kwargs["value"] = value
        return args, kwargs

    attention = detector.transformer.encoder.layers[1].cross_attn_image
    hook = attention.register_forward_pre_hook(intervene, with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()
