"""Quick sanity check on generated COCO annotations.

    python scripts/check_coco.py [path/to/coco_annotations.json]

Verifies image/annotation counts, that every annotation's category_id has a matching
category definition, and prints per-class counts so you can confirm all 6 fastener
classes are present and balanced before uploading to Roboflow.
"""
import json
import sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else "output/coco_data/coco_annotations.json"
d = json.load(open(path))

cats = {c["id"]: c["name"] for c in d["categories"]}
used = Counter(a["category_id"] for a in d["annotations"])

print(f"images:       {len(d['images'])}")
print(f"annotations:  {len(d['annotations'])}")
print(f"categories:   {cats}")
print("per-class annotation counts:")
for cid, name in sorted(cats.items()):
    print(f"  {cid:>2} {name:<16} {used.get(cid, 0)}")

missing = [cid for cid in used if cid not in cats]
if missing:
    print(f"WARNING: annotation category_ids with no category definition: {missing}")
else:
    print("OK: every annotation maps to a defined category.")

if d["annotations"]:
    print(f"sample bbox [x,y,w,h]: {d['annotations'][0]['bbox']}")
