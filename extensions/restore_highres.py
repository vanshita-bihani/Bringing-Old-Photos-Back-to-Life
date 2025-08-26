#!/usr/bin/env python3
"""
restore_highres.py — High‑Resolution extension wrapper for Microsoft’s
"Bringing Old Photos Back to Life" (CVPR 2020) photo restoration pipeline.

⚠️ Attribution
Original restoration model and face enhancement are by the Microsoft Research Asia
team (paper + official repo). This script does NOT modify their model weights.
It adds a tiling + seam‑aware stitching mechanism (and optional super‑resolution)
so large (>1MP) photos can be processed with fewer artifacts.

Your contributions (this file) in a resume-friendly nutshell:
- Patch‑wise restoration with overlap and cosine blending to remove seams.
- Automatic fall‑back to single‑pass for small images.
- Optional Real‑ESRGAN post‑processing for sharper high‑res output.
- Clean CLI + reproducible temp workflow that calls the upstream run.py once.

Why tiling?
The original pretrained model performs best near ~256×256 crops and often
struggles with large resolutions or runs out of GPU memory. Tiling keeps the
model’s receptive field effective and avoids memory spikes. Overlap + blending
prevents visible patch seams.

Impact
- Makes the pipeline scale to high‑resolution scans without re‑training.
- Reduces block artifacts, improves perceptual continuity across patches.
- Clear, demonstrable engineering value you can claim as your work.

Usage
------
python restore_highres.py \
  --repo_dir /path/to/Bringing-Old-Photos-Back-to-Life \
  --input /path/to/your_large_photo.jpg \
  --output /path/to/restored_large_photo.png \
  --tile 512 --overlap 64 --gpu 0 --with_scratch \
  --superres 4  # optional (requires realesrgan)

Batch mode (directory):
python restore_highres.py --repo_dir <repo> --input_dir <images/> --output_dir <out/> --tile 512 --overlap 64 --gpu 0

Requirements (beyond the upstream repo):
- Python 3.8+
- Pillow, numpy, tqdm
- Optional: realesrgan (pip install realesrgan) for post‑SR

Notes
- We invoke the upstream run.py ONCE per batch of tiles to keep it fast.
- If the upstream repo supports an --HR flag, we still tile because our seam-aware
  blending yields better visual continuity for *very* large images.
"""

from __future__ import annotations
import argparse
import os
import sys
import uuid
import shutil
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

# ------------------------------
# Utility: Cosine edge blending
# ------------------------------

def _ramp(n: int) -> np.ndarray:
    """Return a 1D raised-cosine ramp from 0→1 over n pixels (n>=1)."""
    if n <= 0:
        return np.ones((1,), dtype=np.float32)
    x = np.linspace(0, np.pi / 2, num=n, dtype=np.float32)
    return np.sin(x)  # goes 0→1 smoothly


def make_weight_mask(h: int, w: int, overlap: int) -> np.ndarray:
    """Create a 2D blending mask with softened edges using cosine ramps.
    Center ≈1, edges ramp to 0 across the overlap width.
    """
    if overlap <= 0:
        return np.ones((h, w), dtype=np.float32)

    mask = np.ones((h, w), dtype=np.float32)
    r = _ramp(overlap)

    # Horizontal ramps
    mask[:, :overlap] *= r[np.newaxis, :]
    mask[:, -overlap:] *= r[::-1][np.newaxis, :]

    # Vertical ramps
    mask[:overlap, :] *= r[:, np.newaxis]
    mask[-overlap:, :] *= r[::-1][:, np.newaxis]

    return mask


# ------------------------------
# Tiling logic
# ------------------------------

def compute_tiles(H: int, W: int, tile: int, overlap: int) -> List[Tuple[int, int, int, int]]:
    """Return list of tiles as (y0, y1, x0, x1) covering H×W with given tile + overlap."""
    assert tile > 0
    assert 0 <= overlap < tile

    ys = list(range(0, H, tile - overlap))
    xs = list(range(0, W, tile - overlap))
    if ys and ys[-1] + tile < H:
        ys.append(H - tile)
    if xs and xs[-1] + tile < W:
        xs.append(W - tile)

    tiles = []
    for y in ys:
        for x in xs:
            y0 = max(0, min(y, H - tile))
            x0 = max(0, min(x, W - tile))
            y1 = min(H, y0 + tile)
            x1 = min(W, x0 + tile)
            tiles.append((y0, y1, x0, x1))
    return tiles


def save_tiles(img: Image.Image, tiles: List[Tuple[int, int, int, int]], out_dir: Path) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (y0, y1, x0, x1) in enumerate(tiles):
        crop = img.crop((x0, y0, x1, y1))
        p = out_dir / f"tile_{i:04d}_{y0}_{y1}_{x0}_{x1}.png"
        crop.save(p)
        paths.append(str(p))
    return paths


# ------------------------------
# Upstream call wrapper
# ------------------------------

def call_upstream_run(repo_dir: Path, input_folder: Path, output_folder: Path,
                      gpu: int = 0, with_scratch: bool = False, extra_flags: Optional[List[str]] = None) -> None:
    """Call the official run.py to process all images in input_folder into output_folder.
    We intentionally shell out to keep a clean separation from upstream code.
    """
    run_py = repo_dir / "run.py"
    if not run_py.exists():
        raise FileNotFoundError(f"run.py not found at {run_py}. Ensure --repo_dir is correct.")

    cmd = [sys.executable, str(run_py),
           "--input_folder", str(input_folder),
           "--output_folder", str(output_folder),
           "--GPU", str(gpu)]
    if with_scratch:
        cmd.append("--with_scratch")
    if extra_flags:
        cmd.extend(extra_flags)

    print("[INFO] Running upstream pipeline:", " ".join(cmd))
    import subprocess
    subprocess.run(cmd, check=True)


# ------------------------------
# Stitching logic
# ------------------------------

def stitch_tiles(tiles: List[Tuple[int, int, int, int]],
                 restored_dir: Path, H: int, W: int, overlap: int) -> Image.Image:
    """Blend restored tiles back into a single canvas with cosine edge weights."""
    acc = np.zeros((H, W, 3), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)

    for i, (y0, y1, x0, x1) in enumerate(tiles):
        fname = restored_dir / f"tile_{i:04d}_{y0}_{y1}_{x0}_{x1}.png"
        if not fname.exists():
            raise FileNotFoundError(f"Missing restored tile: {fname}")
        tile_img = np.array(Image.open(fname).convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = tile_img.shape
        weight = make_weight_mask(h, w, overlap)[:, :, None]
        acc[y0:y1, x0:x1, :] += tile_img * weight
        wsum[y0:y1, x0:x1, :] += weight

    wsum[wsum == 0] = 1.0
    out = (acc / wsum).clip(0, 1)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8))


# ------------------------------
# Optional: Super‑resolution (Real‑ESRGAN)
# ------------------------------

def apply_superres(img: Image.Image, scale: int = 4, model_name: str = "realesrgan-x4plus") -> Image.Image:
    """Apply Real‑ESRGAN if installed; otherwise return original image."""
    try:
        from realesrgan import RealESRGAN
        import torch
    except Exception as e:
        print("[WARN] realesrgan not installed; skipping SR. To enable: pip install realesrgan")
        return img

    device = "cuda" if hasattr(torch, "cuda") and torch.cuda.is_available() else "cpu"
    try:
        model = RealESRGAN(device, scale)
        model.load_weights(model_name)
        sr = model.predict(np.array(img))
        return Image.fromarray(sr)
    except Exception as e:
        print(f"[WARN] Super-res failed ({e}); returning original image.")
        return img


# ------------------------------
# Main high‑res restoration workflow
# ------------------------------

def restore_image_highres(repo_dir: Path, input_image: Path, output_image: Path,
                          tile: int = 512, overlap: int = 64, gpu: int = 0,
                          with_scratch: bool = False, superres: Optional[int] = None,
                          preserve_exif: bool = True,
                          extra_flags: Optional[List[str]] = None) -> None:
    """High‑res restore a single image via tiling + upstream pipeline + blending.

    - If image fits within tile, we directly call upstream once (no stitching).
    - Else we tile with overlap, call upstream once on all tiles, and stitch.
    - Optionally apply super‑resolution at the end.
    """
    repo_dir = Path(repo_dir)
    input_image = Path(input_image)
    output_image = Path(output_image)
    output_image.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(input_image)
    exif = img.info.get("exif", None) if preserve_exif else None
    W, H = img.size

    if max(W, H) <= tile:
        # Small image → just run upstream directly
        tmp_in = Path(f".tmp_hr_{uuid.uuid4().hex}/in"); tmp_in.mkdir(parents=True, exist_ok=True)
        tmp_out = tmp_in.parent / "out"; tmp_out.mkdir(parents=True, exist_ok=True)
        small_in = tmp_in / input_image.name
        img.save(small_in)
        try:
            call_upstream_run(repo_dir, tmp_in, tmp_out, gpu, with_scratch, extra_flags)
            # Expect the model to output same filename
            outpath = tmp_out / input_image.name
            if not outpath.exists():
                # Some repos write to a fixed name; fallback to first image
                outs = list(tmp_out.glob("*.png")) + list(tmp_out.glob("*.jpg"))
                outpath = outs[0] if outs else None
            if outpath is None:
                raise FileNotFoundError("No output produced by upstream run.py")
            restored = Image.open(outpath).convert("RGB")
        finally:
            shutil.rmtree(tmp_in.parent, ignore_errors=True)
    else:
        # Large image → tile
        tiles = compute_tiles(H, W, tile, overlap)
        tmp_root = Path(f".tmp_hr_{uuid.uuid4().hex}")
        tmp_in = tmp_root / "tiles_in"; tmp_in.mkdir(parents=True, exist_ok=True)
        tmp_out = tmp_root / "tiles_out"; tmp_out.mkdir(parents=True, exist_ok=True)

        try:
            save_tiles(img, tiles, tmp_in)
            call_upstream_run(repo_dir, tmp_in, tmp_out, gpu, with_scratch, extra_flags)
            restored = stitch_tiles(tiles, tmp_out, H, W, overlap)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    if superres:
        restored = apply_superres(restored, scale=superres)

    restored.save(output_image, exif=exif if exif else None)
    print(f"[OK] Saved: {output_image}")


# ------------------------------
# CLI entry point
# ------------------------------

def main():
    p = argparse.ArgumentParser(description="High‑resolution wrapper for Bringing Old Photos Back to Life")
    p.add_argument("--repo_dir", type=Path, required=True, help="Path to upstream repo (folder containing run.py)")
    g_in = p.add_mutually_exclusive_group(required=True)
    g_in.add_argument("--input", type=Path, help="Single input image")
    g_in.add_argument("--input_dir", type=Path, help="Directory of input images")
    p.add_argument("--output", type=Path, help="Output image path (for single input)")
    p.add_argument("--output_dir", type=Path, help="Output directory (for batch)")
    p.add_argument("--tile", type=int, default=512, help="Tile size in pixels")
    p.add_argument("--overlap", type=int, default=64, help="Overlap between tiles in pixels")
    p.add_argument("--gpu", type=int, default=0, help="GPU id to use for upstream run.py")
    p.add_argument("--with_scratch", action="store_true", help="Enable scratch pipeline in upstream")
    p.add_argument("--superres", type=int, choices=[2,3,4], default=None, help="Optional Real‑ESRGAN scale (2/3/4)")
    p.add_argument("--no_exif", action="store_true", help="Do not preserve EXIF metadata")
    p.add_argument("--extra", nargs=argparse.REMAINDER, help="Extra flags passed to upstream run.py (after '--')")

    args = p.parse_args()

    if args.input and not args.output:
        p.error("--output is required when using --input")
    if args.input_dir and not args.output_dir:
        p.error("--output_dir is required when using --input_dir")

    extra_flags = None
    if args.extra:
        # Allow usage like: --extra --HR --something
        extra_flags = [x for x in args.extra if x.startswith("-")]

    if args.input:
        restore_image_highres(
            repo_dir=args.repo_dir,
            input_image=args.input,
            output_image=args.output,
            tile=args.tile,
            overlap=args.overlap,
            gpu=args.gpu,
            with_scratch=args.with_scratch,
            superres=args.superres,
            preserve_exif=not args.no_exif,
            extra_flags=extra_flags,
        )
    else:
        in_dir = args.input_dir
        out_dir = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        images = [p for ext in ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff") for p in in_dir.glob(ext)]
        if not images:
            print(f"[WARN] No images found in {in_dir}")
            return
        for img_path in tqdm(images, desc="Restoring"):
            rel = img_path.relative_to(in_dir)
            out_path = out_dir / rel.with_suffix(".png")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            restore_image_highres(
                repo_dir=args.repo_dir,
                input_image=img_path,
                output_image=out_path,
                tile=args.tile,
                overlap=args.overlap,
                gpu=args.gpu,
                with_scratch=args.with_scratch,
                superres=args.superres,
                preserve_exif=not args.no_exif,
                extra_flags=extra_flags,
            )

if __name__ == "__main__":
    main()
