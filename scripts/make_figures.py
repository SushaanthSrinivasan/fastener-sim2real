#!/usr/bin/env python3
"""Two interview screen-share figures -> output/figures/.
  1) results_bar.png  : real-test mAP@50 by training data (4 bars)
  2) domain_gap.png   : synthetic render vs real photo, with bboxes, showing the scale/pose gap
"""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

BASE = os.environ.get("PROJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE}/output/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 16, "font.family": "DejaVu Sans"})

# ---------- Figure 1: results bar chart ----------
labels = ["960 synthetic\nonly", "20 real\nonly", "960 synthetic\n+ 20 real", "2654 real\n(ceiling)"]
vals = [37.4, 60.0, 65.6, 97.4]
colors = ["#E8743B",  # synthetic only - orange (weak)
          "#1B9E77",  # 20 real only - green (the surprise winner)
          "#3B7DD8",  # synth + 20 real - blue
          "#6E6E6E"]  # ceiling - gray

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.bar(range(4), vals, color=colors, width=0.68, edgecolor="black", linewidth=1.2)
for i, v in enumerate(vals):
    ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=22, fontweight="bold")
ax.set_xticks(range(4))
ax.set_xticklabels(labels, fontsize=17)
ax.set_ylim(0, 105)
ax.set_ylabel("mAP@50  (real test set)", fontsize=19, fontweight="bold")
ax.set_title("ZeroLabel: real-test mAP@50 by training data", fontsize=23, fontweight="bold", pad=16)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="y", labelsize=15)
ax.axhline(0, color="black", linewidth=0.8)
ax.annotate("20 real images beat 960 synthetic",
            xy=(1, 60.0), xytext=(1.05, 80),
            fontsize=16, fontweight="bold", color="#1B9E77",
            ha="left",
            arrowprops=dict(arrowstyle="->", color="#1B9E77", linewidth=2))
fig.tight_layout()
fig.savefig(f"{OUT}/results_bar.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved", f"{OUT}/results_bar.png")


# ---------- pick representative images ----------
def load(coco_json, img_root, fname_has_prefix=False):
    d = json.load(open(coco_json))
    dim = {im["id"]: (im["width"], im["height"], im["file_name"]) for im in d["images"]}
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a["bbox"])
    rows = []
    for iid, (W, H, fn) in dim.items():
        bbs = anns.get(iid, [])
        if not (1 <= len(bbs) <= 3):
            continue
        rels = [math.sqrt(w * h) / math.sqrt(W * H) for (_, _, w, h) in bbs]
        ars = [w / h for (_, _, w, h) in bbs]
        rows.append(dict(path=os.path.join(img_root, fn), bbs=bbs, W=W, H=H,
                         med_rel=sorted(rels)[len(rels) // 2],
                         med_ar=sorted(ars)[len(ars) // 2], n=len(bbs)))
    return rows

syn = load(f"{BASE}/output/coco_data/coco_annotations.json", f"{BASE}/output/coco_data")
real = load(f"{BASE}/real_dataset/test/_annotations.coco.json", f"{BASE}/real_dataset/test")

# Pick REPRESENTATIVE images near the measured medians (not extremes), so the visual is honest:
#   synthetic typical: rel-size ~0.096, aspect ~1.13 (square/top-down)
#   real typical:      rel-size ~0.238, aspect ~0.50 (tall/side-on)
# Prefer single-object images for a clean, unambiguous comparison.
def near(rows, rel_t, ar_t, prefer_single=True):
    def cost(r):
        c = abs(r["med_rel"] - rel_t) / rel_t + 0.5 * abs(r["med_ar"] - ar_t)
        if prefer_single and r["n"] != 1:
            c += 0.3
        return c
    return sorted(rows, key=cost)[0]

syn_pick = near(syn, 0.096, 1.13)
real_pick = near(real, 0.238, 0.50)
print(f"syn pick : rel={syn_pick['med_rel']:.3f} ar={syn_pick['med_ar']:.2f} {os.path.basename(syn_pick['path'])}")
print(f"real pick: rel={real_pick['med_rel']:.3f} ar={real_pick['med_ar']:.2f} {os.path.basename(real_pick['path'])}")


# ---------- Figure 2: domain gap side-by-side ----------
def panel(ax, pick, title, box_color):
    img = Image.open(pick["path"]).convert("RGB")
    ax.imshow(img)
    for (x, y, w, h) in pick["bbs"]:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=box_color, linewidth=3))
    ax.set_title(title, fontsize=22, fontweight="bold", pad=10)
    ax.set_xticks([]); ax.set_yticks([])

fig, axes = plt.subplots(1, 2, figsize=(13, 7.2))
panel(axes[0], syn_pick, "Synthetic (train)", "#E8743B")
panel(axes[1], real_pick, "Real (test)", "#1B9E77")
fig.suptitle("The domain gap", fontsize=24, fontweight="bold", y=0.99)
cap = ("Synthetic objects ~2.5× smaller in frame and too top-down (aspect 1.13 vs real 0.50)\n"
       "— the measured distribution gap that capped zero-label synthetic at 37%")
fig.text(0.5, 0.02, cap, ha="center", fontsize=15, style="italic")
fig.tight_layout(rect=[0, 0.07, 1, 0.96])
fig.savefig(f"{OUT}/domain_gap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved", f"{OUT}/domain_gap.png")
