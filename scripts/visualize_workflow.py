"""Build a minimal English SVG workflow using one audited fit sample.

Run: python scripts/visualize_workflow.py
Photos are embedded losslessly; labels and arrows are SVG vector elements.
"""

from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/inspection_workflow.svg"
SAMPLE_ID = "11810"


def embedded_png(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    manifest = ROOT / "data/manifests/dataset_manifest.jsonl"
    records = {r["sample_id"]: r for r in map(json.loads, manifest.read_text(encoding="utf-8").splitlines())}
    row = records[SAMPLE_ID]
    fit_ids = set((ROOT / "data/splits/train.txt").read_text().split())
    if SAMPLE_ID not in fit_ids or row["split"] != "train":
        raise ValueError("The illustrated sample must belong to the fit split")
    paths = [ROOT / "data/raw/KolektorSDD2" / row[key] for key in ("image_path", "mask_path")]
    for path, key in zip(paths, ("image_sha256", "mask_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
            raise ValueError(f"Audited bytes changed: {path}")
    with Image.open(paths[0]) as source:
        original = source.convert("RGB")
    with Image.open(paths[1]) as source:
        mask = np.asarray(source.convert("L")) > 127
    if mask.shape != (original.height, original.width):
        raise ValueError("Mask geometry mismatch")
    if int(mask.sum()) != row["defect_area_px"] or int(mask.any()) != row["label"]:
        raise ValueError("Audited annotation changed")
    overlay = np.array(original).copy()
    overlay[mask] = np.rint(0.4 * overlay[mask] + 0.6 * np.array([244, 83, 67])).astype(np.uint8)
    pictures = [original, Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB"), Image.fromarray(overlay)]
    labels = ["Original", "Ground Truth Mask", "Defect Overlay"]
    elements = []
    for center, label, picture in zip((185, 550, 915), labels, pictures):
        elements.append(f'<text x="{center}" y="66" text-anchor="middle" font-size="25" font-weight="600">{label}</text>')
        elements.append(f'<image x="{center - 105}" y="100" width="210" height="545" preserveAspectRatio="xMidYMid meet" href="{embedded_png(picture)}"/>')
    for start, end in ((320, 405), (685, 770)):
        elements.append(f'<path d="M {start} 370 H {end}" stroke="#149FA3" stroke-width="3" fill="none" marker-end="url(#arrow)"/>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="755" viewBox="0 0 1100 755" role="img" aria-labelledby="title description">
  <title id="title">Surface defect inspection workflow</title>
  <desc id="description">Original training image {SAMPLE_ID}, its ground truth mask, and the same image with the annotated defect highlighted in red. These are dataset annotations, not model predictions.</desc>
  <metadata>{json.dumps({"sample_id": SAMPLE_ID, "image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"], "mask_threshold": 127, "overlay_alpha": 0.6, "dataset_license": "CC BY-NC-SA 4.0"})}</metadata>
  <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="#149FA3"/></marker></defs>
  <rect width="1100" height="755" rx="20" fill="#F6F8FA"/>
  <g font-family="Segoe UI, Helvetica, Arial, sans-serif" fill="#1F2937">
    {''.join(elements)}
    <text x="550" y="692" text-anchor="middle" font-size="17" fill="#596773">Ground truth illustration · not model predictions</text>
    <text x="550" y="726" text-anchor="middle" font-size="13" fill="#596773">KolektorSDD2 · Božič, Tabernik &amp; Skočaj (2021) · CC BY-NC-SA 4.0</text>
  </g>
</svg>
'''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")
    print(OUT)
    print(f"Verified fit sample {SAMPLE_ID}: hashes, dimensions, label and {int(mask.sum())} defect pixels")


if __name__ == "__main__":
    main()
