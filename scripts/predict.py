"""
Segment nuclei in csPWS images without ground truth.

For every image the script saves the binary mask (`<name>_mask.png`, 0/255)
and, with --save_images, the probability map and a contour overlay.

Example:
    python scripts/predict.py --weights checkpoints/weight_focal_dice_nc3_hyformer.hdf5 \
        --input data/new_images --output_dir predictions/ --save_images
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hgatformer import create_model_from_pretrained, segment_image  # noqa: E402
from hgatformer.visualization import save_outputs  # noqa: E402

IMAGE_EXTENSIONS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="Local .hdf5 file or hf_hub:<user>/<repo>.")
    parser.add_argument("--input", required=True, help="An image file or a folder of images.")
    parser.add_argument("--output_dir", default="predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--no_postprocess", action="store_true")
    parser.add_argument("--save_images", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if os.path.isdir(args.input):
        paths = [os.path.join(args.input, n) for n in sorted(os.listdir(args.input)) if n.lower().endswith(IMAGE_EXTENSIONS)]
    else:
        paths = [args.input]
    if not paths:
        raise SystemExit(f"No images found in {args.input}")

    os.makedirs(args.output_dir, exist_ok=True)
    model = create_model_from_pretrained(args.weights)

    for path in paths:
        key = os.path.splitext(os.path.basename(path))[0]
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read {path}")

        prediction, probability = segment_image(
            model, image,
            threshold=args.threshold,
            postprocess=not args.no_postprocess,
            stride=args.stride,
            batch_size=args.batch_size,
            use_tta=not args.no_tta,
        )
        cv2.imwrite(os.path.join(args.output_dir, f"{key}_mask.png"), prediction * 255)
        if args.save_images:
            save_outputs(os.path.join(args.output_dir, "images"), key, image, probability, prediction)
        print(f"{key}: {int(prediction.sum())} nuclear pixels")


if __name__ == "__main__":
    main()
