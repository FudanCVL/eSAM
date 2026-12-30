# eSAM: Editing SAM3 Attention for Training-Free Referring Segmentation

**NeurIPS 2026** · Yaoting Wang, Yun Zhou, Hengrui Hu, Chang Liu, Henghui Ding

eSAM segments objects in images and videos from a referring expression. It edits
cross-attention in the second fusion layer of a frozen SAM 3 model. No training
or additional eSAM checkpoint is needed.

## Installation

Use Linux, Python 3.12, Git and an NVIDIA GPU with BF16 support. In a fresh
environment, install the CUDA build of PyTorch first. For CUDA 12.6:

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
python -m spacy download en_core_web_sm
```

The package pins [native SAM 3](https://github.com/facebookresearch/sam3/tree/2ec3c0711a9719ac324388adc662e471f8fe2168)
as an external dependency. Obtain access to the [SAM 3 checkpoint](https://huggingface.co/facebook/sam3)
and save `sam3.pt` under `checkpoints/`. The spatial prior uses
[CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) through Transformers.
Its weights are downloaded on first use. For offline inference, pass the local
CLIPSeg directory as `prior=` or `--prior`. The original models and datasets
remain subject to their respective terms.

## Image inference

```python
from PIL import Image
from esam import ImageSegmenter

model = ImageSegmenter("checkpoints/sam3.pt")
mask = model.predict(Image.open("image.jpg"), "the person holding a blue umbrella")
Image.fromarray(mask).save("mask.png")
```

Use `generalized=True` for queries that may have no target. The full expression
is evaluated first. If its mask is empty, eSAM can retry with the first noun or
proper noun while keeping the original spatial prior. In generalized mode the
retry also requires a non-empty prediction from unedited SAM 3. The decision
uses only the image and expression.

## Video inference

Pass all frames of one video in chronological order. The directory must contain
the same ordered JPEG sequence that SAM 3 will load, e.g. zero-padded filenames.

```python
from pathlib import Path
from PIL import Image
from esam.video import VideoSegmenter

frames = sorted(Path("frames").glob("*.jpg"))
model = VideoSegmenter("checkpoints/sam3.pt")
masks = model.predict(frames, "the horse standing still")
out = Path("outputs/masks")
out.mkdir(parents=True, exist_ok=True)
for i, mask in masks.items():
    Image.fromarray(mask).save(out / (frames[i].stem + ".png"))
```

The returned dictionary maps zero-based frame indices to boolean masks.
Missing predictions count as empty. The edit applies during prompting and is
removed before propagation. If the first mask remains empty after the noun
retry, temporal consensus uses up to three uniformly spaced probes. It links
candidates by mask IoU, prioritizes persistent tracks and propagates from
the selected anchor in both directions. Use `consensus=False` for Ref-DAVIS17.

## Main-table evaluation

Run from the repository root. Supply trusted REFER annotations (including
the original pickle files). The image benchmarks share this layout:

```text
data/ris/
  images/train2014/*.jpg
  refcoco/{instances.json,refs(unc).p}
  refcoco+/{instances.json,refs(unc).p}
  refcocog/{instances.json,refs(umd).p}
  grefs/{instances.json,grefs(unc).json}
```

Each video benchmark has its own root:

```text
data/refdavis/
  ImageSets/2017/val.txt
  davis_text_annotations/Davis17_annot1.txt
  JPEGImages/480p/<video>/*.jpg
  Annotations/480p/<video>/*.png
data/refytvos/
  meta_expressions/valid/meta_expressions.json
  valid/JPEGImages/<video>/*.jpg
  valid/Annotations/<video>/<expression_id>/*.png
data/mevis/
  valid/meta_expressions.json
  valid/mask_dict.json
  valid/JPEGImages/<video>/*.jpg
```

Use the annotated validation splits. Ref-YouTube-VOS requires expression-level
masks. MeViS uses `valid` (2,236 expressions), not `valid_u`.

```bash
ckpt=checkpoints/sam3.pt
for dataset in refcoco refcoco+ grefcoco; do
  for split in val testA testB; do
    python evaluate.py "$dataset" --root data/ris --split "$split" --checkpoint "$ckpt" --output "outputs/${dataset}_${split}.json"
  done
done
for split in val test; do
  python evaluate.py refcocog --root data/ris --split "$split" --checkpoint "$ckpt" --output "outputs/refcocog_${split}.json"
done
for dataset in refdavis refytvos mevis; do
  python evaluate.py "$dataset" --root "data/$dataset" --checkpoint "$ckpt" --output "outputs/$dataset.json"
done
```

Image evaluation reports overall IoU (summed intersections divided by summed
unions) and mean per-expression IoU. When both masks are empty, the
expression scores 1 on gRefCOCO and 0 on the other image benchmarks. Overall
IoU is 0 if the summed union is zero.
Video evaluation averages J and F over annotated frames within each expression,
then averages expressions equally. MeViS expressions with no annotated frames
are skipped. Predictions are resized to the annotation
canvas by nearest-neighbor interpolation when needed. All scores are percentages.

## Implementation

- `esam/core.py` builds the CLIPSeg prior and applies Attention Mask Editing
  and Value Tensor Editing with a temporary PyTorch hook.
- `esam/image.py` handles single-image inference and the generalized empty-mask rule.
- `esam/video.py` handles video initialization, temporal consensus and propagation.
- `evaluation/` contains benchmark readers and scoring functions.

The spatial prior is sigmoid-normalized, min-max scaled and resized to 72 × 72.
At layer 1 (zero-based), the attention bias is −10h for the start token and
+5h for enhanced positions. Their value inputs are scaled by 0.7 and 1.5,
respectively, before projection. SAM 3 retains its original padding mask.
