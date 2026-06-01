#!/usr/bin/env python3
"""Option-3 quick test: fake the scale shift on EXISTING synthetic (no Blender regen).

Diagnosis: synthetic objects fill ~9.6% of the frame (median rel linear size 0.096); real
objects fill ~23.8% (median 0.238) — synthetic is ~2.5x too small, so RF-DETR (which resizes
to 512) learns the wrong size prior. This builds dataset 'Bz' by taking object-centric ZOOM
crops of the synthetic train/valid images, with crop sizes chosen so each object reaches a
target rel-size sampled from the REAL distribution. Real test split is copied UNCHANGED.

If B-zoomed beats plain B on the real test, the scale hypothesis is confirmed and the proper
fix is a Blender regen (camera closer + angled, not top-down). Aspect ratio (synth 1.13 vs
real 0.50) is a 3D-pose issue a 2D crop can't fix — that's the Blender follow-up.

Reads the already-canonical 6-class B/{train,valid} (built by build_local_datasets.py).
"""
import json, os, shutil, math, random
from collections import defaultdict
from PIL import Image

DATA_ROOT = os.environ.get("FASTENER_DATA", os.path.expanduser("~/fastener_data"))
SRC = f"{DATA_ROOT}/B"
REAL_REF = f"{DATA_ROOT}/A/train/_annotations.coco.json"
DEST = f"{DATA_ROOT}/Bz"
SEED = 42
MAX_ANCHORS_PER_IMG = 3          # cap crops from multi-object images
MIN_KEEP_FRAC = 0.30             # drop a neighbour bbox if <30% survives the crop
MIN_BOX_PX = 4
rng = random.Random(SEED)


def real_relsizes():
    """Per-class real rel-size lists, so each synthetic object is zoomed to match the size
    distribution of its OWN class (real CarriageBolt is big, real Nut is small, etc.)."""
    d = json.load(open(REAL_REF))
    dim = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
    by_cat = defaultdict(list)
    for a in d["annotations"]:
        W, H = dim[a["image_id"]]; w, h = a["bbox"][2], a["bbox"][3]
        if w > 0 and h > 0:
            r = math.sqrt(w * h) / math.sqrt(W * H)
            if 0.04 <= r <= 0.60:                  # clip extreme tails -> sane zoom factors
                by_cat[a["category_id"]].append(r)
    return by_cat


def build_split(split, targets):
    src_dir = os.path.join(SRC, split)
    out_dir = os.path.join(DEST, split)
    os.makedirs(out_dir, exist_ok=True)
    d = json.load(open(os.path.join(src_dir, "_annotations.coco.json")))
    cats = d["categories"]
    anns_by_img = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    out_images, out_anns = [], []
    img_id = 0; ann_id = 1
    for im in d["images"]:
        anns = anns_by_img.get(im["id"], [])
        if not anns:
            continue
        W, H = im["width"], im["height"]
        path = os.path.join(src_dir, im["file_name"])
        pil = Image.open(path).convert("RGB")
        anchors = anns if len(anns) <= MAX_ANCHORS_PER_IMG else rng.sample(anns, MAX_ANCHORS_PER_IMG)
        for ai, anchor in enumerate(anchors):
            ax, ay, aw, ah = anchor["bbox"]
            s_obj = math.sqrt(aw * ah)
            t = rng.choice(targets[anchor["category_id"]])   # per-class target rel-size from real
            L = s_obj / t                           # crop side so anchor/crop = t
            L = max(64.0, min(L, float(min(W, H)))) # clamp: no upscaling past whole image
            cx, cy = ax + aw / 2, ay + ah / 2
            left = min(max(cx - L / 2, 0), W - L)
            top = min(max(cy - L / 2, 0), H - L)
            left, top, L = int(round(left)), int(round(top)), int(round(L))
            crop = pil.crop((left, top, left + L, top + L)).resize((640, 640), Image.BILINEAR)
            f = 640.0 / L
            fname = f"z_{im['id']:06d}_{ai}.jpg"
            crop.save(os.path.join(out_dir, fname), quality=92)
            for a in anns:
                x, y, w, h = a["bbox"]
                # intersect with crop window
                nx0, ny0 = max(x, left), max(y, top)
                nx1, ny1 = min(x + w, left + L), min(y + h, top + L)
                iw, ih = nx1 - nx0, ny1 - ny0
                if iw <= 0 or ih <= 0:
                    continue
                if (iw * ih) < MIN_KEEP_FRAC * (w * h):       # too much cut off
                    continue
                bx, by, bw, bh = (nx0 - left) * f, (ny0 - top) * f, iw * f, ih * f
                if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                    continue
                out_anns.append({"id": ann_id, "image_id": img_id, "category_id": a["category_id"],
                                 "bbox": [bx, by, bw, bh], "area": bw * bh, "iscrowd": 0})
                ann_id += 1
            out_images.append({"id": img_id, "file_name": fname, "width": 640, "height": 640})
            img_id += 1
    json.dump({"images": out_images, "annotations": out_anns, "categories": cats},
              open(os.path.join(out_dir, "_annotations.coco.json"), "w"))
    return len(out_images), len(out_anns)


def main():
    targets = real_relsizes()
    print("real per-class target rel-sizes (median):",
          {cid: round(sorted(v)[len(v)//2], 3) for cid, v in sorted(targets.items())})
    for split in ("train", "valid"):
        ni, na = build_split(split, targets)
        print(f"  Bz/{split}: {ni} imgs  {na} anns")
    # real test unchanged
    shutil.copytree(os.path.join(SRC, "test"), os.path.join(DEST, "test"), dirs_exist_ok=True)
    print("  Bz/test: copied real test unchanged")
    print("Done:", DEST)


if __name__ == "__main__":
    main()
