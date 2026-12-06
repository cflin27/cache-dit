"""Report matched PNG pairs with per-prompt PSNR and SSIM."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    references = set(path.name for path in args.reference.glob("case-*.png"))
    candidates = set(path.name for path in args.candidate.glob("case-*.png"))
    if not references or references != candidates:
        parser.error("reference and candidate must have the same nonempty list of case PNG files")
    pairs = []
    for name in sorted(references):
        with Image.open(args.reference / name) as left, Image.open(args.candidate / name) as right:
            if left.size != right.size:
                parser.error(f"unexpected size mismatch for {name}")
            reference = np.asarray(left.convert("RGB"))
            candidate = np.asarray(right.convert("RGB"))
        psnr = float(peak_signal_noise_ratio(reference, candidate, data_range=255)) if not np.array_equal(
            reference, candidate) else math.inf
        ssim = float(structural_similarity(reference, candidate, channel_axis=-1, data_range=255))
        pairs.append(dict(case=name, psnr_db=psnr, ssim=ssim))
    metrics = dict(
        pairs=pairs,
        psnr_db_mean=float(np.mean([p["psnr_db"] for p in pairs])),
        psnr_db_min=min(p["psnr_db"] for p in pairs),
        ssim_mean=float(np.mean([p["ssim"] for p in pairs])),
        ssim_min=min(p["ssim"] for p in pairs),
    )
    for row in (metrics, *pairs):
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                row[key] = "Infinity" if value > 0 else "-Infinity"
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
