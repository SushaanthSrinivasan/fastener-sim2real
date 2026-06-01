#!/usr/bin/env python3
"""Build the A/B/C sim2real experiment datasets for local RF-DETR training.

Test set is ALWAYS the real tanmai test split (253 imgs) — the zero-label number.
  A (real baseline / ceiling):  train=2654 real,           valid=273 real,  test=253 real
  B (zero real label):          train=960 syn,             valid=240 syn,   test=253 real
  C (synth + 20 real / kicker): train=960 syn + 20 real,   valid=240 syn,   test=253 real

CRITICAL: synthetic and real COCO files use different category-id orderings AND different
names (carriage_bolt vs CarriageBolt, hex_nut vs Nut, ...). RF-DETR's loader builds
cat2label = {id:i for i,id in enumerate(sorted(cats.keys()))} PER SPLIT, so if any split's
`categories` array differs the train/test label spaces silently diverge and eval is garbage.
We therefore canonicalize EVERY split of EVERY experiment to one flat 6-class array (below),
remapping all annotations by NAME, and copy images to local ext4 for fast training I/O.
"""
import json, os, shutil, random
from collections import defaultdict

BASE = os.environ.get("PROJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.environ.get("FASTENER_DATA", os.path.expanduser("~/fastener_data"))
SEED = 42

# Canonical flat 6-class space (matches real's class ids 1..6; id-0 'Fasteners' placeholder dropped;
# supercategory 'none' => RF-DETR treats it as flat => class_names = these 6 in id order, num_classes=6).
CANON = [
    {"id": 1, "name": "CarriageBolt", "supercategory": "none"},
    {"id": 2, "name": "FlatWasher",   "supercategory": "none"},
    {"id": 3, "name": "HexBolt",      "supercategory": "none"},
    {"id": 4, "name": "Nut",          "supercategory": "none"},
    {"id": 5, "name": "RClip",        "supercategory": "none"},
    {"id": 6, "name": "SplitWasher",  "supercategory": "none"},
]
NAME2ID = {c["name"]: c["id"] for c in CANON}
ID2NAME = {c["id"]: c["name"] for c in CANON}

# Synthetic source names -> canonical names (real names already canonical).
SYN_NAME_TO_CANON = {
    "carriage_bolt": "CarriageBolt",
    "hex_bolt":      "HexBolt",
    "hex_nut":       "Nut",
    "flat_washer":   "FlatWasher",
    "split_washer":  "SplitWasher",
    "r_clip":        "RClip",
}


def load_source(json_path, img_root, kind):
    """Return list of normalized samples: {src_path, w, h, anns:[{cat,bbox,area}]}.

    kind: 'syn' applies SYN_NAME_TO_CANON; 'real' uses names directly (skips id-0 placeholder).
    """
    d = json.load(open(json_path))
    srccat_to_name = {c["id"]: c["name"] for c in d["categories"]}
    anns_by_img = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    samples = []
    for im in d["images"]:
        src_path = os.path.join(img_root, im["file_name"])
        out_anns = []
        for a in anns_by_img.get(im["id"], []):
            src_name = srccat_to_name[a["category_id"]]
            if kind == "syn":
                canon_name = SYN_NAME_TO_CANON[src_name]
            else:
                if src_name not in NAME2ID:  # skip 'Fasteners' placeholder (never used anyway)
                    continue
                canon_name = src_name
            out_anns.append({
                "cat": NAME2ID[canon_name],
                "bbox": [float(x) for x in a["bbox"]],
                "area": float(a.get("area", a["bbox"][2] * a["bbox"][3])),
            })
        samples.append({
            "src_path": src_path,
            "w": im["width"], "h": im["height"],
            "anns": out_anns,
            "prefix": "syn_" if kind == "syn" else "real_",
        })
    return samples


def write_split(samples, out_dir):
    """Copy images (prefixed basename) + write _annotations.coco.json with CANON categories."""
    os.makedirs(out_dir, exist_ok=True)
    images, annotations = [], []
    ann_id = 1
    for i, s in enumerate(samples):
        fname = s["prefix"] + os.path.basename(s["src_path"])
        shutil.copy(s["src_path"], os.path.join(out_dir, fname))
        images.append({"id": i, "file_name": fname, "width": s["w"], "height": s["h"]})
        for a in s["anns"]:
            annotations.append({
                "id": ann_id, "image_id": i, "category_id": a["cat"],
                "bbox": a["bbox"], "area": a["area"], "iscrowd": 0,
            })
            ann_id += 1
    coco = {"images": images, "annotations": annotations, "categories": CANON}
    json.dump(coco, open(os.path.join(out_dir, "_annotations.coco.json"), "w"))
    # per-class instance counts
    pc = defaultdict(int)
    for a in annotations:
        pc[ID2NAME[a["category_id"]]] += 1
    return len(images), len(annotations), dict(pc)


def pick_balanced_real(real_train, n=20):
    """Pick n real-train images covering all 6 classes, round-robin by class (deterministic)."""
    by_class = defaultdict(list)
    for idx, s in enumerate(real_train):
        for cid in {a["cat"] for a in s["anns"]}:
            by_class[cid].append(idx)
    rng = random.Random(SEED)
    for cid in by_class:
        rng.shuffle(by_class[cid])
    chosen, cursors = [], {cid: 0 for cid in by_class}
    classes = sorted(by_class.keys())
    while len(chosen) < n:
        progressed = False
        for cid in classes:
            if len(chosen) >= n:
                break
            lst, cur = by_class[cid], cursors[cid]
            while cur < len(lst) and lst[cur] in chosen:
                cur += 1
            if cur < len(lst):
                chosen.append(lst[cur]); cursors[cid] = cur + 1; progressed = True
        if not progressed:
            break
    return [real_train[i] for i in chosen]


def main():
    print("Loading sources...")
    syn = load_source(f"{BASE}/output/coco_data/coco_annotations.json",
                      f"{BASE}/output/coco_data", "syn")
    real = {s: load_source(f"{BASE}/real_dataset/{s}/_annotations.coco.json",
                           f"{BASE}/real_dataset/{s}", "real")
            for s in ("train", "valid", "test")}
    print(f"  syn={len(syn)}  real train/valid/test = "
          f"{len(real['train'])}/{len(real['valid'])}/{len(real['test'])}")

    # Deterministic 80/20 synthetic train/val split
    syn_shuf = syn[:]
    random.Random(SEED).shuffle(syn_shuf)
    n_train = int(round(len(syn) * 0.8))
    syn_train, syn_valid = syn_shuf[:n_train], syn_shuf[n_train:]

    real20 = pick_balanced_real(real["train"], 20)
    print(f"  C extra: {len(real20)} real imgs, classes covered = "
          f"{sorted({ID2NAME[a['cat']] for s in real20 for a in s['anns']})}")

    experiments = {
        "A": {"train": real["train"],        "valid": real["valid"], "test": real["test"]},
        "B": {"train": syn_train,            "valid": syn_valid,     "test": real["test"]},
        "C": {"train": syn_train + real20,   "valid": syn_valid,     "test": real["test"]},
    }

    for exp, splits in experiments.items():
        print(f"\n=== Experiment {exp} ===")
        for split, samples in splits.items():
            out_dir = os.path.join(DEST, exp, "valid" if split == "valid" else split)
            ni, na, pc = write_split(samples, out_dir)
            print(f"  {split:5}: {ni:5} imgs  {na:5} anns  {pc}")

    print("\nDone. Datasets at", DEST)


if __name__ == "__main__":
    main()
