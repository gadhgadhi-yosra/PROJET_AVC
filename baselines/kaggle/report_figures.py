"""Qualitative figure for the report: T1 | expert mask | model A | model B on the slice with the largest lesion.

usage (system Python 3.10, which has nibabel + matplotlib):
  py -3.10 kaggle/report_figures.py OUT.png RUN_A RUN_B CASE [CASE ...]
Prediction masks must be downloaded first: py -3.11 kaggle/run.py get RUN CASE.nii.gz ...
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "nnUNet_raw" / "Dataset601_ATLAS3"
RUNS = HERE / "runs"
LABEL = {"final-unet": "U-Net (plain)", "final-resenc": "ResEnc U-Net", "test": "U-Net, 1.5 h test",
         "opt-unet": "U-Net (plain), 8 h + opt", "opt-resenc": "ResEnc U-Net, 8 h + opt"}
# optional: REF_A / REF_B env vars name earlier runs whose Dice is printed in brackets, e.g. "(8 h: 0.92)"
import os
REF = {k: os.environ.get(k) for k in ("REF_A", "REF_B")}
FILL = (0.90, 0.30, 0.10)   # one colour for every mask, so the panels compare shape, not colour


def canon(path):
    return np.asarray(nib.as_closest_canonical(nib.load(str(path))).dataobj)


def pred_path(run, case):
    hits = [p for p in (RUNS / run / "output").rglob(f"{case}.nii.gz")]
    if not hits:
        sys.exit(f"missing prediction {run}/{case}: py -3.11 kaggle/run.py get {run} {case}.nii.gz")
    return hits[0]


def metrics(run):
    f = next((RUNS / run / "output").rglob("nnunet_validation_metrics_cases.csv"))
    return {r["case"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}


def main(out, run_a, run_b, cases):
    ma, mb = metrics(run_a), metrics(run_b)
    ra = metrics(REF["REF_A"]) if REF["REF_A"] else None
    rb = metrics(REF["REF_B"]) if REF["REF_B"] else None
    ref = lambda m, case: f"  (8 h: {float(m[case]['dice']):.2f})" if m else ""
    fig, axes = plt.subplots(len(cases), 4, figsize=(12, 3.2 * len(cases)), squeeze=False)
    for row, case in zip(axes, cases):
        ts = (RAW / "imagesTs" / f"{case}_0000.nii.gz").exists()
        t1 = canon(RAW / ("imagesTs" if ts else "imagesTr") / f"{case}_0000.nii.gz").astype(np.float32)
        gt = canon(RAW / ("labelsTs" if ts else "labelsTr") / f"{case}.nii.gz") > 0
        pa, pb = canon(pred_path(run_a, case)) > 0, canon(pred_path(run_b, case)) > 0
        z = int(np.argmax(gt.sum((0, 1)))) if gt.any() else int(np.argmax(pa.sum((0, 1))))
        sl = lambda v: np.rot90(v[:, :, z])  # axial, anterior up, patient's left on the right (radiological)
        img = sl(t1)
        brain = img > np.percentile(img[img > 0], 2) if (img > 0).any() else np.ones_like(img, bool)
        ys, xs = np.where(brain)
        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        lo, hi = np.percentile(img[brain], [1, 99.5])
        r = ma[case]
        info = f"{case} · {r['site']} · {'OOD' if r['split'] == 'OOD' else 'ID'} · lesion {float(r['gt_ml']):.1f} mL"
        panels = [("T1 MRI\n" + info, None), ("Expert mask", gt),
                  (f"{LABEL.get(run_a, run_a)}\nDice {float(ma[case]['dice']):.2f}{ref(ra, case)}", pa),
                  (f"{LABEL.get(run_b, run_b)}\nDice {float(mb[case]['dice']):.2f}{ref(rb, case)}", pb)]
        for ax, (title, m) in zip(row, panels):
            ax.imshow(img[box], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            if m is not None:
                s = sl(m)[box].astype(float)
                ax.imshow(np.dstack([np.broadcast_to(c, s.shape) for c in FILL] + [s * 0.45]), interpolation="nearest")
                if s.any():
                    ax.contour(s, levels=[0.5], colors=[FILL], linewidths=1.2)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor="white")
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
