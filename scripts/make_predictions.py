#!/usr/bin/env python3
"""Curated prediction-overlay panels for a possible 'show me the model working' moment.

Runs the trained RF-DETR C model (synthetic + 20 real) on REAL test photos it never saw,
auto-selects (via GT matching) a mix of clean detections + one HONEST failure case, and
renders boxes+labels. Outputs to output/figures/predictions/ + a single contact sheet.
"""
import json, os, math, random
import numpy as np
import cv2
import supervision as sv
from rfdetr import RFDETRSmall

BASE = os.environ.get("PROJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.environ.get("FASTENER_RUNS", os.path.expanduser("~/fastener_runs"))
DATA_ROOT = os.environ.get("FASTENER_DATA", os.path.expanduser("~/fastener_data"))
CKPT = os.path.join(RUNS_ROOT, "C", "checkpoint_best_ema.pth")
TEST = os.path.join(DATA_ROOT, "C", "test")          # canonical 6-class names == model labels
OUT = f"{BASE}/output/figures/predictions"
THR = 0.5
SAMPLE = 90
os.makedirs(OUT, exist_ok=True)
random.seed(7)


def iou(a, b):
    ax0, ay0, ax1, ay1 = a; bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


# ground truth (xyxy + class name) per image
d = json.load(open(f"{TEST}/_annotations.coco.json"))
id2name = {c["id"]: c["name"] for c in d["categories"]}
id2file = {im["id"]: im["file_name"] for im in d["images"]}
gt = {im["file_name"]: [] for im in d["images"]}
for a in d["annotations"]:
    fn = id2file[a["image_id"]]
    x, y, w, h = a["bbox"]
    gt[fn].append((id2name[a["category_id"]], [x, y, x + w, y + h]))

model = RFDETRSmall(pretrain_weights=CKPT)
print("class_names:", model.class_names)

files = [im["file_name"] for im in d["images"] if gt[im["file_name"]]]
random.shuffle(files)
files = files[:SAMPLE]

scored = []
for fn in files:
    det = model.predict(os.path.join(TEST, fn), threshold=THR)
    if len(det) > 1:
        det = det.with_nms(threshold=0.5, class_agnostic=True)   # dedupe overlapping DETR queries
    preds = [(str(cn), list(map(float, xy)), float(c))
             for cn, xy, c in zip(det.data.get("class_name", []), det.xyxy, det.confidence)]
    G = gt[fn]
    used = set(); matched = 0; mislabel = 0
    for (pn, pxy, pc) in preds:
        best, bj = 0.0, -1
        for j, (gn, gxy) in enumerate(G):
            if j in used:
                continue
            i = iou(pxy, gxy)
            if i > best:
                best, bj = i, j
        if best > 0.5 and bj >= 0:
            used.add(bj)
            if G[bj][0] == pn:
                matched += 1
            else:
                mislabel += 1
    n_gt = len(G); n_fp = len(preds) - matched - mislabel
    missed = n_gt - matched - mislabel
    scored.append(dict(fn=fn, preds=preds, gt=G, n_gt=n_gt, matched=matched,
                       missed=missed, mislabel=mislabel, n_fp=n_fp,
                       src=det.metadata["source_image"]))

good = [s for s in scored if s["n_gt"] >= 1 and s["missed"] == 0 and s["mislabel"] == 0 and s["n_fp"] <= 1]
good.sort(key=lambda s: (-s["matched"], s["n_fp"]))        # most correct objects, fewest FPs
misses = [s for s in scored if (s["missed"] > 0 or s["mislabel"] > 0) and s["matched"] >= 1 and s["n_gt"] <= 4]
misses.sort(key=lambda s: (-s["matched"], s["missed"] + s["mislabel"]))  # mostly-right, ONE clear error

# diversify good picks by class signature
picks, seen = [], set()
for s in good:
    key = tuple(sorted({p[0] for p in s["preds"]}))
    if key not in seen:
        picks.append(s); seen.add(key)
    if len(picks) == 5:
        break
for s in good:                                              # backfill if too few unique signatures
    if len(picks) == 5: break
    if s not in picks: picks.append(s)
honest = misses[0] if misses else None
print(f"selected {len(picks)} clean + {'1 miss' if honest else 'no miss found'}")

box_ann = sv.BoxAnnotator(thickness=3)
lab_ann = sv.LabelAnnotator(text_scale=0.7, text_thickness=2, text_padding=5,
                            text_position=sv.Position.TOP_LEFT)


def render(s, tag):
    img = cv2.cvtColor(s["src"], cv2.COLOR_RGB2BGR)
    det = sv.Detections(
        xyxy=np.array([p[1] for p in s["preds"]], dtype=float).reshape(-1, 4),
        confidence=np.array([p[2] for p in s["preds"]], dtype=float),
        class_id=np.arange(len(s["preds"])))
    labels = [f"{p[0]} {p[2]:.0%}" for p in s["preds"]]
    img = box_ann.annotate(img, det)
    img = lab_ann.annotate(img, det, labels)
    if tag == "miss":   # mark what it missed in red, so the failure is explicit + honest
        used = set()
        for (pn, pxy, pc) in s["preds"]:
            best, bj = 0.0, -1
            for j, (gn, gxy) in enumerate(s["gt"]):
                if j in used: continue
                i = iou(pxy, gxy)
                if i > best: best, bj = i, j
            if best > 0.5: used.add(bj)
        for j, (gn, gxy) in enumerate(s["gt"]):
            if j not in used:
                x0, y0, x1, y1 = map(int, gxy)
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)
                cv2.putText(img, f"MISSED: {gn}", (x0, max(y0 - 8, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    out = os.path.join(OUT, f"{tag}.png")
    cv2.imwrite(out, img)
    return out, img


paths = []
tiles = []
for i, s in enumerate(picks, 1):
    p, im = render(s, f"{i:02d}_clean"); paths.append(p); tiles.append(im)
    print(f"  {os.path.basename(p)}: {s['n_gt']} objs, all correct")
if honest:
    p, im = render(honest, "miss"); paths.append(p); tiles.append(im)
    print(f"  miss.png: gt={honest['n_gt']} matched={honest['matched']} "
          f"missed={honest['missed']} mislabel={honest['mislabel']} fp={honest['n_fp']}")

# contact sheet (single screenshare image): 2 rows x 3
h = min(t.shape[0] for t in tiles); w = min(t.shape[1] for t in tiles)
tiles = [cv2.resize(t, (w, h)) for t in tiles]
while len(tiles) < 6:
    tiles.append(np.full((h, w, 3), 255, np.uint8))
row1 = np.hstack(tiles[:3]); row2 = np.hstack(tiles[3:6])
sheet = np.vstack([row1, row2])
cv2.imwrite(f"{BASE}/output/figures/predictions_contact_sheet.png", sheet)
print("saved contact sheet ->", f"{BASE}/output/figures/predictions_contact_sheet.png")
print("panels in", OUT)
