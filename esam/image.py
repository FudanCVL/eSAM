"""Single-image segmentation with optional generalized-RIS empty handling."""

import numpy as np
import torch
from PIL import Image

from .core import HeadNoun, Prior, edit


class ImageSegmenter:
    def __init__(self, checkpoint, prior="CIDAS/clipseg-rd64-refined"):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint), load_from_HF=False
        )
        self.processor = Sam3Processor(self.model, confidence_threshold=0.15)
        self.prior = Prior(prior)
        self.noun = HeadNoun()

    @torch.inference_mode()
    def predict(self, image, text, *, generalized=False):
        """Return an H x W boolean mask. Only RGB pixels and text guide inference."""
        image = image.convert("RGB")
        text = text.strip()
        if not text:
            raise ValueError("Expected a non-empty expression")
        heat = self.prior(image, text)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(image)

        def infer(prompt):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = self.processor.set_text_prompt(state=state, prompt=prompt)
            if len(result["masks"]) == 0:
                return np.zeros(image.size[::-1], dtype=bool)
            mask = result["masks"][result["scores"].argmax()].reshape(
                result["masks"].shape[-2:]
            )
            return np.asarray(
                Image.fromarray(mask.cpu().numpy().astype(bool)).resize(
                    image.size, Image.Resampling.NEAREST
                )
            )

        with edit(self.model, text, heat):
            mask = infer(text)
        if mask.any():
            return mask
        head = self.noun(text)
        if head == text or (generalized and not infer(text).any()):
            return mask
        with edit(self.model, head, heat):
            return infer(head)
