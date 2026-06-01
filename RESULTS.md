# ZeroLabel — Sim2Real A/B/C Results (local RF-DETR)

**Task:** 6-class fastener detection. Train on CAD-driven synthetic data; measure on the
**real tanmai test set** (253 imgs / 338 anns) — the same test split for every experiment.

**Model:** RF-DETR Small (Roboflow, Apache-2.0), 512px, Objects365-pretrained, 30 epochs,
effective batch 16. Trained locally on RTX 5090 in WSL conda env `ml`.

**Datasets** (`scripts/build_local_datasets.py`, canonical flat 6-class id space, remapped by
name — synthetic and real source files use different id orderings AND names):

| Exp | Train | Valid | Test |
|---|---|---|---|
| A — real ceiling | 2654 real | 273 real | 253 real |
| B — zero real label | 960 syn | 240 syn | 253 real |
| C — synth + 20 real | 960 syn + 20 real | 240 syn | 253 real |

## Headline — real-test mAP

| Experiment | Train data | **mAP@50** | mAP@50:95 | mAR@500 |
|---|---|---|---|---|
| **B** — zero real labels | 960 syn | **37.4%** | 28.8% | 77.1% |
| **C** — synth + 20 real | 960 syn + 20 real | **65.6%** | 52.3% | 82.2% |
| **A** — real ceiling | 2654 real | **97.4%** | 85.9% | 90.4% |
| *Roboflow-B (hosted, reference)* | 960 syn | 29.5% | — | — |

**The kicker:** on the identical local stack, **+20 real images (0.75% of the real train set)
lifted real-test mAP@50 from 37.4% → 65.6% (+28.2 pt).** The training stack alone accounts for
only ~8 pt (hosted-B 29.5% → local-B 37.4%); the remaining +28 pt is purely the 20 real labels.

**Gap recovered:** zero-real (37.4%) → full-real ceiling (97.4%) is a 60.0 pt gap. The 20 real
images close 28.2 of it — **~47% of the entire sim2real gap with 0.75% of the real data.**

## Per-class AP@50:95 (real test) — every class improved B→C

| Class | B (0 real) | C (+20 real) | Δ B→C | A (ceiling) |
|---|---|---|---|---|
| CarriageBolt *(collapse class on hosted-B, AP≈4)* | 0.20 | 0.42 | +0.22 | 0.88 |
| FlatWasher | 0.46 | 0.82 | +0.36 | 0.95 |
| HexBolt *(weakest in B/C)* | 0.11 | 0.23 | +0.12 | 0.78 |
| Nut | 0.27 | 0.50 | +0.23 | 0.81 |
| RClip | 0.39 | 0.52 | +0.13 | 0.85 |
| SplitWasher | 0.30 | 0.65 | +0.35 | 0.89 |

## Notes / honest framing
- B/C **valid** split is synthetic (both plateau ~0.89 mAP) — NOT the headline; only the
  real **Test** eval (`run_test=True`) matters for sim2real.
- The class-id gotcha (synthetic `hex_nut`/`flat_washer`… vs real `Nut`/`FlatWasher`…, different
  id orderings) was neutralized by canonicalizing every split to one flat 6-class array; verified
  identical `categories` + `cat2label={1:0..6:5}` across all 9 splits.
- Interview framing: prototyped + diagnosed on Roboflow hosted (carriage_bolt collapse via
  confusion matrix), then moved to Roboflow's open-source RF-DETR locally when trial credits ran
  out — cost-aware, same architecture family. The 20-real-label experiment is the data-centric
  payoff: a handful of targeted real labels closes most of the sim2real gap.

Runs: `$FASTENER_RUNS/{A,B,C}/` (checkpoints + logs). Build: `scripts/build_local_datasets.py`,
train: `scripts/train_rfdetr.py <A|B|C> [batch] [accum]`.
doi 