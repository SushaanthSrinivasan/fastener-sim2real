#!/usr/bin/env python3
"""Dead-simple inference: point at a folder of images -> overlays with boxes + labels.

Backup for a live 'show me the model working' moment. Run the morning-of to confirm it's
warm and produce fresh outputs. Default model = C (synthetic + 20 real).

Usage:
  python scripts/infer.py                              # C model on real test, 8 images
  python scripts/infer.py --images <dir> --out <dir> --thr 0.5 --max 8 --ckpt <path.pth>
"""
import os, glob, argparse
import numpy as np, cv2, supervision as sv
from rfdetr import RFDETRSmall

ROOT = os.environ.get("PROJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.environ.get("FASTENER_RUNS", os.path.expanduser("~/fastener_runs"))
DATA_ROOT = os.environ.get("FASTENER_DATA", os.path.expanduser("~/fastener_data"))
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(RUNS_ROOT, "C", "checkpoint_best_ema.pth"))
ap.add_argument("--images", default=os.path.join(DATA_ROOT, "C", "test"))
ap.add_argument("--out", default=os.path.join(ROOT, "output", "figures", "infer_out"))
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--max", type=int, default=8)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

files = sorted(f for f in glob.glob(os.path.join(a.images, "*"))
               if f.lower().endswith((".jpg", ".jpeg", ".png")))[: a.max]
model = RFDETRSmall(pretrain_weights=a.ckpt)
print("classes:", model.class_names, "| images:", len(files))

box = sv.BoxAnnotator(thickness=3)
lab = sv.LabelAnnotator(text_scale=0.7, text_thickness=2, text_padding=5)
for f in files:
    det = model.predict(f, threshold=a.thr)
    if len(det) > 1:
        det = det.with_nms(threshold=0.5, class_agnostic=True)
    img = cv2.cvtColor(det.metadata["source_image"], cv2.COLOR_RGB2BGR)
    names = det.data.get("class_name", [""] * len(det))
    labels = [f"{n} {c:.0%}" for n, c in zip(names, det.confidence)]
    img = box.annotate(img, det)
    img = lab.annotate(img, det, labels)
    out = os.path.join(a.out, "pred_" + os.path.basename(f))
    cv2.imwrite(out, img)
    print(f"  {os.path.basename(f)}: {len(det)} detections -> {out}")
print("done ->", a.out)
