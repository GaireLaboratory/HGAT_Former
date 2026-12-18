# HGAT-Former

## A hybrid CNN–Transformer for nuclei segmentation in label-free csPWS microscopy

[Paper](#reference) | [Download model](#1-getting-the-weights) | [Quick start](#3-segmenting-an-image) | [Cite](#reference)

Shahin Alom, *et al.* <!-- TODO: full author list -->

Gaire's Interdisciplinary Lab, North Carolina A&T State University

**Abstract:** Chromatin-sensitive partial wave spectroscopic (csPWS) microscopy measures nanoscale chromatin organization in live cells without labels, but per-nucleus analysis first needs accurate nuclear masks. Nuclei in label-free csPWS images have low contrast and faint boundaries, which makes segmentation hard for standard convolutional networks.

Here, we introduce **HGAT-Former**, a hybrid CNN–Transformer encoder–decoder that combines group-normalized convolutions with gated channel transformation (GCT), multi-scale dilated convolutions, hybrid channel–spatial attention and a Transformer bottleneck for global context. Trained with a compound Focal + Dice + NC3 loss, where NC3 adds core, contour and transition-band supervision derived from the binary mask, HGAT-Former produces pixel-wise nuclear probability maps that are turned into individual nuclei for downstream PWS measurements.

<!-- TODO: replace with the final abstract and key numbers from the paper. -->

<img src="_readme/hgatformer_architecture.png" width="100%">

## What is HGAT-Former?

**HGAT-Former** is a segmentation network for csPWS feature images (Σ, brightfield and single-wavelength reflectance). It takes a 512 × 512 grayscale patch and returns a 512 × 512 nuclear probability map. Larger images are predicted with overlapping patches.

- ***Architecture.*** A four-stage U-shaped encoder–decoder with skip connections. Each stage uses Conv–GroupNorm–GCT blocks and a hybrid attention block that fuses sequential (channel → spatial) and parallel (channel + spatial) attention with a residual connection. The first three encoder stages add multi-scale dilated convolutions (rates 1, 2, 4, 8). The 32 × 32 bottleneck holds a Transformer encoder layer with a learnable positional embedding and 12-head self-attention. Two deep-supervision heads (256² and 128² stages) are used during training. The model has 12.15 M parameters.
- ***Why group normalization?*** The 512 × 512 inputs and attention layers limit the batch size. Group normalization computes statistics within each sample, so it does not depend on the batch size.
- ***What is in this repository?*** `hgatformer` builds the network, loads the released checkpoints, segments full images with sliding-window inference and flip test-time augmentation, and evaluates predictions (IoU, Dice, sensitivity, specificity, Hausdorff distance in µm, pixel accuracy and balanced pixel accuracy). <!-- TODO: add training code and the NC3 loss when released. -->

## Updates

- **12/2026**: Code and pretrained weights released. <!-- TODO: update -->

## Installation

**Hardware:** Inference runs on a GPU or CPU. A 1024 × 1024 image (9 patches, 4 flips) takes a few seconds on a GPU.

**Software:** HGAT-Former was trained with TensorFlow 2.10 (Keras 2) and Python 3.10. The checkpoints are Keras 2 HDF5 files, so use **TensorFlow 2.10–2.15**. TensorFlow 2.16 and later ship Keras 3, which is not supported.

```bash
git clone https://github.com/<your-github-username>/HGAT-Former.git
cd HGAT-Former
python -m venv hgat_env
source hgat_env/bin/activate        # Windows: hgat_env\Scripts\activate
pip install -e .
```

Check the installation:

```bash
pip install pytest
pytest tests/
```

### 1. Getting the weights

Two checkpoints are released. They share the same architecture and differ only in the training loss.

| Checkpoint | Training loss | File |
|:---|:---|:---|
| **HGAT-Former (recommended)** | Focal + Dice + NC3 | `weight_focal_dice_nc3_HGAT-Former.hdf5` |
| HGAT-Former (Focal) | Focal | `weight_focal_HGAT-Former.hdf5` |

Download them from <!-- TODO: link --> [Hugging Face](https://huggingface.co/<your-hf-username>/HGAT-Former) or the [GitHub Releases page](https://github.com/<your-github-username>/HGAT-Former/releases), and place them in `checkpoints/`. 
The files are about 141 MB each.

### 2. Preparing images

HGAT-Former expects single-channel 8-bit csPWS feature images. The released models were trained on 512 × 512 patches cut from 1024 × 1024 images at 120 nm per pixel. Masks are 8-bit images in which nuclei are bright.

```
data/test/
├── img/   A549_bf_cell_1.png, U2OS_rms_cell_2.png, ...
└── msk/   A549_bf_cell_1.png, U2OS_rms_cell_2.png, ...   (same filenames)
```

Images do not need to be 512 × 512: the image is padded if smaller, and larger images are tiled with overlapping 512 × 512 patches (stride 256) whose probabilities are averaged. Each patch is L2-normalized along its rows with `tf.keras.utils.normalize(axis=1)`, as during training.

### 3. Segmenting an image

```python
import cv2
from hgatformer import create_model_from_pretrained, segment_image

model = create_model_from_pretrained("checkpoints/weight_focal_dice_nc3_HGAT-Former.hdf5")
# or, from Hugging Face:
# model = create_model_from_pretrained("hf_hub:<your-hf-username>/HGAT-Former")

image = cv2.imread("data/test/img/A549_bf_cell_1.png", cv2.IMREAD_GRAYSCALE)
mask, probability = segment_image(model, image, threshold=0.5)

print(mask.shape, probability.shape)   # (H, W) uint8 {0, 1}, (H, W) float32 [0, 1]
```

`segment_image` thresholds the probability map and postprocesses the mask (3 × 3 closing, hole filling and removal of components smaller than 20 pixels, 0.288 µm²). Pass `postprocess=False` to skip this, or `use_tta=False` to disable the four-way flip test-time augmentation.

> **Note**
> The network has three outputs during training (`nuclei_mask`, `aux2_out`, `aux1_out`). Inference uses only the main `nuclei_mask` head.

### 4. Command-line tools

Segment a folder of images (no ground truth):

```bash
python scripts/predict.py \
    --weights checkpoints/weight_focal_dice_nc3_HGAT-Former.hdf5 \
    --input data/new_images --output_dir predictions --save_images
```

Evaluate against ground-truth masks:

```bash
python scripts/evaluate.py \
    --weights checkpoints/weight_focal_dice_nc3_HGAT-Former.hdf5 \
    --image_dir data/test/img --mask_dir data/test/msk \
    --threshold 0.5 --output_dir results --save_images
```

`evaluate.py` writes `results/metrics.csv` with one row per image plus mean and median rows (three decimals). Image/mask pairs can also be listed in a CSV with columns `image,mask` (see `examples/pairs_example.csv`) and passed with `--pairs`. With `--save_images`, each image gets a probability map, binary mask, nucleus-only image and overlays (red = false negative, green = false positive, yellow = true positive; contours: ground truth red, prediction green).

## Training details

| Setting | Value |
|:---|:---|
| Input | 512 × 512 × 1 patches |
| Framework | TensorFlow / Keras 2.10 |
| Optimizer | Adam, learning rate 1 × 10⁻⁴ |
| Loss | Focal + Dice + NC3 on every head |
| Deep-supervision weights | `nuclei_mask` 1.0, `aux2_out` 0.4, `aux1_out` 0.2 |
| Normalization | GroupNorm (8 groups), GCT |

<!-- TODO: add batch size, epochs, augmentation, data split. -->

## Results

# Loss Function Comparison for HGAT-Former model


| Loss | IoU | Dice | Sensitivity | Specificity | HD (µm) | Pixel Acc. | Balanced Acc. |
|:---|---:|---:|---:|---:|---:|---:|---:|
| BCE | 0.816 | 0.893 | 0.921 | 0.982 | 5.231 | 0.983 | 0.953 |
| Focal | 0.825 | 0.908 | 0.918 | 0.982 | 5.115 | 0.983 | 0.952 |
| Dice | 0.821 | 0.904 | 0.928 | 0.984 | 6.096 | 0.981 | 0.950 |
| IoU | 0.815 | 0.906 | 0.925 | 0.982 | 5.323 | 0.982 | 0.949 |
| BCE + Dice | 0.833 | 0.904 | 0.920 | 0.985 | 4.460 | 0.982 | 0.953 |
| BCE + IoU | 0.832 | 0.912 | 0.916 | 0.987 | 4.575 | 0.983 | 0.950 |
| Focal + Dice | 0.841 | 0.916 | 0.917 | 0.986 | 5.400 | 0.983 | 0.952 |
| Focal + IoU | 0.834 | 0.912 | 0.911 | 0.982 | 4.718 | 0.984 | 0.950 |
| BCE + Focal + Dice + IoU | 0.840 | 0.913 | 0.913 | 0.981 | 4.585 | 0.985 | 0.964 |
| NC3 | 0.823 | 0.903 | 0.911 | 0.983 | 11.950 | 0.979 | 0.953 |
| **Focal + Dice + NC3** | **0.849** | **0.927** | **0.942** | **0.989** | **3.139** | **0.989** | **0.965** |

## Repository structure

```
HGAT-Former/
├── _readme/                     figures used in this README
├── hgatformer/
│   ├── components/
│   │   ├── layers.py            CustomGroupNormalization, GCT, LearnablePositionEmbedding
│   │   └── blocks.py            conv, dilated, attention, Transformer and head blocks
│   ├── model.py                 build_hgatformer()
│   ├── inference.py             create_model_from_pretrained(), segment_image()
│   ├── postprocessing.py        closing, hole filling, small-object removal
│   ├── metrics.py               IoU, Dice, sensitivity, specificity, HD (µm)
│   └── visualization.py         overlays and PNG outputs
├── scripts/
│   ├── predict.py               segment new images
│   └── evaluate.py              evaluate against masks, write metrics.csv
├── tests/test_hgatformer.py
├── examples/pairs_example.csv
├── checkpoints/                 put downloaded .hdf5 weights here
├── setup.py
└── requirements.txt
```

## License and terms of use

This code is released under the [MIT License](LICENSE). <!-- TODO: confirm license with your lab -->

## Acknowledgements

This work was supported in part by the U.S. National Science Foundation (Grant No. 2504331) and the 
National Institutes of Health (Grant Nos. U54CA268084 and R01CA225002). The funding body 
had no role in study design, data collection and analysis, or manuscript preparation. 
The authors thank all current and former members of the Backman Laboratory who helped in collecting 
the data used in this study.  The authors specifically thank Dr. Ali Daneshkhah for 
generating the initial ground-truth annotations.

## Contact

For questions, open an issue or email Shahin Alom (`malom1@aggies.ncat.edu`) . <!-- TODO -->

## Reference

If you find this work useful, please cite our paper:

<!-- TODO: replace with the published citation. -->
```bibtex
@article{alom2026hgatformer,
  title   = {HGAT-Former: a hybrid CNN-Transformer for nuclei segmentation in label-free csPWS microscopy},
  author  = {Alom, Shahin and others},
  journal = {TBD},
  year    = {2026}
}
```
