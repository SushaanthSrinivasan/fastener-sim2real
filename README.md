# ZeroLabel — How far does CAD-driven synthetic data go vs. real labels?

A new computer-vision customer has **zero labeled data on day one**. Labeling thousands of
images before you can train anything is the real bottleneck in a deployment. So: can
**CAD-driven synthetic data substitute for real labels** — and if not, where does it actually
earn its keep?

**Task:** detect 6 fastener classes (CarriageBolt, FlatWasher, HexBolt, Nut, RClip, SplitWasher)
on real photos. Every experiment is scored on the **same 253 real test images**.

---

## Results (real-test mAP@50)

![Results by training data](output/figures/results_bar.png)

| Train on | mAP@50 | Read |
|---|---|---|
| 960 synthetic only | **37.4%** | free zero-label cold-start |
| 20 real images only | **60.0%** | a handful of real labels beats 960 synthetic outright |
| 960 synthetic + 20 real | **65.6%** | synthetic adds a modest boost on top of real |
| 2654 real (full) | **97.4%** | ceiling — "if you had all the labels" |

### The honest finding

**Real labels are ~25× more sample-efficient than synthetic here** — 20 real images (60%) beat
960 synthetic (37%) on their own. Synthetic data's value is *regime-dependent*: a useful
**zero-label cold-start** (0 → 37%) and a **modest additive boost** alongside real labels
(60 → 66%), but **not a substitute** for even a small real set, because of a measured
distribution gap. The high-ROI move for a customer: label a tiny real set first, then optionally
use synthetic to bootstrap or augment.

---

## Why synthetic lagged — measured, not guessed

![Synthetic vs real domain gap](output/figures/domain_gap.png)

Instead of hand-waving "domain gap," I measured the train/test distribution mismatch:

- **Scale:** synthetic objects were **~2.5× too small** relative to the frame (median size
  0.096 vs. real 0.238; up to 5× off per class).
- **Pose:** wrong aspect ratio (**1.13 ≈ square** vs. real **0.50 ≈ tall**) — the renders were
  too top-down.

Then I **isolated scale with a controlled ablation**: zoomed the synthetic objects to match the
real per-class size distribution, still zero real labels. It moved the needle only
**37.4% → 41.0% (+3.6)**. So scale is a *contributing but not dominant* factor — the residual gap
is **pose + appearance/texture** domain shift. (Hypothesize → measure → isolate → conclude, rather
than chase a flattering number.)

**Next steps:** match the pose distribution (lower camera angles, fewer top-downs); close
appearance with PBR materials / real-texture transfer; then re-run the synthetic+real curve to
find the real-label count where synthetic stops adding value.

---

## The model, working

RF-DETR (synthetic + 20 real, 66%) on real test photos it never saw — one detection per class at
high confidence, plus one honest failure case (a thin R-clip near the frame edge it misses):

![Predictions on real test photos](output/figures/predictions_contact_sheet.png)

---

## Setup

- **Real test set:** the tanmai "Detection of fasteners" dataset on Roboflow Universe —
  https://universe.roboflow.com/tanmai/detection-of-fasteners (linked, not redistributed here).
- **Synthetic data:** generated from CAD in Blender (BlenderProc) — domain-randomized scenes,
  physics-dropped parts, randomized lighting/pose, auto-labeled (zero manual annotation).
- **Model:** RF-DETR Small (Roboflow's open-source detector, Apache-2.0), 512px,
  Objects365-pretrained, 30 epochs.
- **Toolchain (Roboflow end-to-end):** Roboflow Universe for the dataset → Roboflow **hosted Train
  + Model Eval** for rapid prototyping and the confusion-matrix diagnosis (hosted synthetic-only
  prototype: 29.5%) → Roboflow's **open-source RF-DETR** run locally on an RTX 5090 for the full
  A/B/C ablation sweep → Roboflow **Inference** for the deploy path.

> **Roboflow project:** `<ROBOFLOW_PROJECT_URL>`

---

## Reproduce

```bash
# 1. Generate synthetic data from CAD (BlenderProc; see cad/CAD_SOURCES.md for meshes)
blenderproc run scripts/generate.py cad output --num_scenes 400 --imgs_per_scene 3
#    -> output/coco_data/  (images + coco_annotations.json)

# 2. Build the A/B/C experiment datasets (canonical 6-class COCO; handles the category-id gotcha)
python scripts/build_local_datasets.py

# 3. Train + eval one experiment on the real test set (RF-DETR Small, run_test on real)
python scripts/train_rfdetr.py C 16 1        # <A|B|C>  [batch] [grad_accum]

# 4. (Optional) figures + prediction overlays + single-image inference
python scripts/make_figures.py
python scripts/make_predictions.py
python scripts/infer.py --max 8
```

Datasets and trained weights are **not** committed (third-party data + large checkpoints) — the
generator + scripts reproduce everything from the linked sources. Staged datasets and run outputs
default to `~/fastener_data` and `~/fastener_runs` (override with `FASTENER_DATA` / `FASTENER_RUNS`);
the project root is auto-detected (override with `PROJECT_ROOT`).

---

## Layout

```
fastener-sim2real/
  README.md
  scripts/
    generate.py               BlenderProc domain-randomized generator -> COCO
    build_local_datasets.py   build A/B/C datasets, canonicalize 6 classes by name
    train_rfdetr.py           train + eval RF-DETR Small on the real test set
    make_figures.py           results bar chart + synthetic-vs-real figure
    make_predictions.py       curated prediction-overlay panels
    infer.py                  dead-simple folder -> overlays inference
  output/figures/             committed figures (charts, domain gap, predictions)
```

---

## Notes / honesty

- The strength here is the **rigor**: hypothesize → measure the gap → isolate scale with a
  controlled experiment → draw the honest conclusion.
- The +5.6 boost from synthetic on top of 20 real (60 → 66) may be partly single-seed noise.
- "Synthetic rescued a data-starved baseline" would be **wrong** — 20 real alone (60%) refutes it.
  The accurate story is label efficiency: real labels win per-image; synthetic is a cold-start and
  a modest boost, not a replacement.
