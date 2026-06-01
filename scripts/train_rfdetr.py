#!/usr/bin/env python3
"""Train + eval RF-DETR Small for one A/B/C experiment on the real tanmai test set.

Usage:  python scripts/train_rfdetr.py <A|B|C>

RFDETRSmall native resolution = 512. num_classes (6) + class_names are auto-detected
from the dataset's flat 6-class _annotations.coco.json (see build_local_datasets.py).
run_test=True => evaluates the real test split each eval round; the test mAP@50 is the
zero-label sim2real headline (B) / data-centric kicker (C). Fixed 30 epochs, no early
stop, so A/B/C are directly comparable.
"""
import sys, os, json

EXP = sys.argv[1] if len(sys.argv) > 1 else "C"
assert EXP.isalnum(), f"bad experiment name {EXP}"  # maps to fastener_data/<EXP>
# optional: batch_size, grad_accum_steps (effective batch = product; keep =16 across runs)
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ACCUM = int(sys.argv[3]) if len(sys.argv) > 3 else 4
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 30

DATA_ROOT = os.environ.get("FASTENER_DATA", os.path.expanduser("~/fastener_data"))
RUNS_ROOT = os.environ.get("FASTENER_RUNS", os.path.expanduser("~/fastener_runs"))
DATA = f"{DATA_ROOT}/{EXP}"
OUT = f"{RUNS_ROOT}/{EXP}"
os.makedirs(OUT, exist_ok=True)

from rfdetr import RFDETRSmall

print(f"[{EXP}] dataset_dir={DATA}  output_dir={OUT}", flush=True)
model = RFDETRSmall()  # resolution=512 by default

model.train(
    dataset_dir=DATA,
    output_dir=OUT,
    epochs=EPOCHS,
    batch_size=BATCH,
    grad_accum_steps=ACCUM,     # effective batch = BATCH*ACCUM (keep 16 across runs)
    run_test=True,              # evaluate the real test split -> headline number
    log_per_class_metrics=True, # per-class AP on the real test set
    early_stopping=False,       # fixed 30 epochs for A/B/C comparability
    tensorboard=False,
    wandb=False,
    num_workers=8,
)

print(f"[{EXP}] training complete. Artifacts in {OUT}", flush=True)
# leave a marker so the launcher knows it finished cleanly
open(os.path.join(OUT, "_DONE.txt"), "w").write(f"{EXP} done\n")
