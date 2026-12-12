"""
Evaluate HGAT-Former on images with ground-truth masks.

Image/mask pairs are matched by filename, or listed in a CSV with columns
`image,mask`. For each image the script reports IoU, Dice, sensitivity,
specificity, Hausdorff distance (um), pixel accuracy and balanced pixel
accuracy, writes `metrics.csv` (per image + mean and median), and optionally
saves PNG overlays.

Examples:
    python scripts/evaluate.py --weights checkpoints/weight_focal_dice_nc3_hyformer.hdf5 \
        --image_dir data/test/img --mask_dir data/test/msk --output_dir results/ --save_images

    python scripts/evaluate.py --weights hf_hub:<user>/HGAT-Former --pairs pairs.csv
"""

import argparse
import csv
import gc
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hgatformer import create_model_from_pretrained, segment_image  # noqa: E402
from hgatformer.metrics import calculate_pixel_metrics, calculate_hausdorff_distance  # noqa: E402
from hgatformer.visualization import save_outputs  # noqa: E402

IMAGE_EXTENSIONS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")
METRIC_NAMES = ["IoU", "Dice", "Sensitivity", "Specificity", "HD (um)", "Pixel Accuracy", "Balanced Pixel Accuracy"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="Local .hdf5 file or hf_hub:<user>/<repo>.")
    parser.add_argument("--image_dir", help="Folder of test images.")
    parser.add_argument("--mask_dir", help="Folder of masks with the same filenames as the images.")
    parser.add_argument("--pairs", help="CSV with columns image,mask (alternative to the two folders).")
    parser.add_argument("--output_dir", default="results", help="Where metrics.csv and images are written.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold (default 0.5).")
    parser.add_argument("--stride", type=int, default=256, help="Sliding-window stride in pixels.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--no_tta", action="store_true", help="Disable four-way flip test-time augmentation.")
    parser.add_argument("--no_postprocess", action="store_true", help="Skip closing / hole filling / small-object removal.")
    parser.add_argument("--save_images", action="store_true", help="Save probability maps and overlays.")
    parser.add_argument("--mask_threshold", type=int, default=25, help="Mask pixels > this value are foreground (8-bit).")
    return parser.parse_args()


def collect_pairs(args):
    if args.pairs:
        with open(args.pairs, newline="") as handle:
            pairs = [(row["image"], row["mask"]) for row in csv.DictReader(handle)]
    elif args.image_dir and args.mask_dir:
        pairs = []
        for name in sorted(os.listdir(args.image_dir)):
            if name.lower().endswith(IMAGE_EXTENSIONS):
                mask_path = os.path.join(args.mask_dir, name)
                if not os.path.isfile(mask_path):
                    raise FileNotFoundError(f"No mask for {name} in {args.mask_dir}")
                pairs.append((os.path.join(args.image_dir, name), mask_path))
    else:
        raise SystemExit("Provide --pairs or both --image_dir and --mask_dir.")

    if not pairs:
        raise SystemExit("No image/mask pairs found.")

    keys = [os.path.splitext(os.path.basename(image))[0] for image, _ in pairs]
    if len(set(keys)) != len(keys):
        raise SystemExit("Image filenames must be unique; output files would overwrite each other.")
    return pairs


def main():
    args = parse_args()
    pairs = collect_pairs(args)
    os.makedirs(args.output_dir, exist_ok=True)

    model = create_model_from_pretrained(args.weights)
    print(f"Loaded {args.weights} | threshold {args.threshold:.3f} | {len(pairs)} images")

    rows = []
    for image_path, mask_path in pairs:
        key = os.path.splitext(os.path.basename(image_path))[0]
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Could not read {image_path} / {mask_path}")
        if image.shape != mask.shape:
            raise ValueError(f"Shape mismatch for {key}: {image.shape} vs {mask.shape}")

        # Same as (mask / 255 > 0.10) for 8-bit masks.
        ground_truth = (mask > args.mask_threshold).astype(np.uint8)

        prediction, probability = segment_image(
            model, image,
            threshold=args.threshold,
            postprocess=not args.no_postprocess,
            stride=args.stride,
            batch_size=args.batch_size,
            use_tta=not args.no_tta,
        )

        metrics = calculate_pixel_metrics(ground_truth, prediction)
        metrics["HD (um)"] = calculate_hausdorff_distance(ground_truth, prediction)
        rows.append({"Filename": os.path.basename(image_path), **metrics})

        if args.save_images:
            save_outputs(os.path.join(args.output_dir, "images"), key, image, probability, prediction, ground_truth)

        print(f"{key}: " + ", ".join(f"{name} {metrics[name]:.3f}" for name in METRIC_NAMES))

    # Summary rows (HD may be inf when a mask is empty; use finite values).
    summary = []
    for label, reducer in (("MEAN", np.mean), ("MEDIAN", np.median)):
        values = {}
        for name in METRIC_NAMES:
            column = np.array([row[name] for row in rows], dtype=float)
            column = column[np.isfinite(column)]
            values[name] = float(reducer(column)) if column.size else float("nan")
        summary.append({"Filename": label, **values})

    csv_path = os.path.join(args.output_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Filename"] + METRIC_NAMES)
        writer.writeheader()
        for row in rows + summary:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()})

    for row in summary:
        print(f"{row['Filename']}: " + ", ".join(f"{name} {row[name]:.3f}" for name in METRIC_NAMES))
    print("Saved", csv_path)

    del model
    gc.collect()


if __name__ == "__main__":
    main()
