"""Numbers for the report: paired U-Net vs ResEnc comparison, curves, breakdowns. py -3.10 kaggle/report_analysis.py"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "report"
OUT.mkdir(exist_ok=True)
NAMES = {"test": "U-Net 1.5 h test", "final-unet": "U-Net 8 h", "final-resenc": "ResEnc 8 h"}


def cases(run):
    return pd.read_csv(next((RUNS / run / "output").rglob("nnunet_validation_metrics_cases.csv")))


def curves(run):
    txt = "\n".join(f.read_text(encoding="utf-8", errors="ignore")
                    for f in sorted((RUNS / run / "output").rglob("training_log_*.txt")))
    parts = re.split(r"^.*?Epoch (\d+)\s*$", txt, flags=re.M)
    rows = []
    for ep, b in zip(parts[1::2], parts[2::2]):
        g = lambda p: (float(m.group(1)) if (m := re.search(p, b)) else np.nan)
        rows.append({"run": NAMES[run], "epoch": int(ep), "lr": g(r"Current learning rate: ([\d.e+-]+)"),
                     "train_loss": g(r"train_loss (-?[\d.]+)"), "val_loss": g(r"val_loss (-?[\d.]+)"),
                     "pseudo_dice": g(r"Pseudo dice \[(?:np\.float32\()?([\d.]+)"),
                     "epoch_time_s": g(r"Epoch time: ([\d.]+) s")})
    return pd.DataFrame(rows)


def boot_mean(x, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


runs = ["test", "final-unet", "final-resenc"]
C = {r: cases(r) for r in runs}
for r, d in C.items():
    print(f"{r}: {len(d)} rows, ID {sum(d.split == 'ID')}, OOD {sum(d.split == 'OOD')}, "
          f"empty gt {sum(d.gt_ml == 0)}, nan dice {d.dice.isna().sum()}")
    js = json.loads((RUNS / r / "output" / "nnunet" / "run_summary.json").read_text(encoding="utf-8-sig"))
    print("   ", {k: js.get(k) for k in ("minutes", "epochs", "train_end_min", "val_end_min", "ood_minutes", "plans")},
          "epoch s", np.mean(js["epoch_time_s"]).round(1))

# ---- paired comparison U-Net vs ResEnc
u, s = C["final-unet"], C["final-resenc"]
m = u.merge(s, on=["case", "split"], suffixes=("_u", "_r"))
m = m[m.gt_ml_u > 0]
print("\nPaired (non-empty masks):")
for sp in ("ID", "OOD", "all"):
    d = m if sp == "all" else m[m.split == sp]
    diff = d.dice_r - d.dice_u
    lo, hi = boot_mean(diff.values)
    w = stats.wilcoxon(d.dice_r, d.dice_u)
    print(f"  {sp:4} n={len(d)}  U-Net {d.dice_u.mean():.3f}  ResEnc {d.dice_r.mean():.3f}  diff {diff.mean():+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}]  Wilcoxon p={w.pvalue:.3f}  ResEnc better in {(diff > 0).mean():.0%}")
    for k in ("lesion_f1", "abs_vol_diff_ml", "hd95_mm"):
        print(f"       {k}: U {d[k + '_u'].mean():.3f} / R {d[k + '_r'].mean():.3f}  (median HD95 "
              f"{d.hd95_mm_u.median():.1f}/{d.hd95_mm_r.median():.1f})" if k == "hd95_mm" else
              f"       {k}: U {d[k + '_u'].mean():.3f} / R {d[k + '_r'].mean():.3f}")
ens = None

# ---- breakdown tables
rows = []
for r in runs:
    d = C[r][C[r].gt_ml > 0]
    for sp in ("ID", "OOD"):
        e = d[d.split == sp]
        rows.append({"model": NAMES[r], "split": sp, "group": "all", "n": len(e), "dice": e.dice.mean(),
                     "dice_median": e.dice.median(), "lesion_f1": e.lesion_f1.mean()})
        for key in ("lesion_size", "stage"):
            for gname, g in e.groupby(key):
                rows.append({"model": NAMES[r], "split": sp, "group": f"{key}: {gname}", "n": len(g),
                             "dice": g.dice.mean(), "dice_median": g.dice.median(), "lesion_f1": g.lesion_f1.mean()})
T = pd.DataFrame(rows)
T.to_csv(OUT / "breakdown.csv", index=False)
print("\n", T.pivot_table(index=["split", "group"], columns="model", values="dice").round(3).to_string())

# per-site OOD + worst centres
site = pd.concat([C[r][C[r].gt_ml > 0].assign(model=NAMES[r]) for r in runs]).groupby(
    ["split", "site", "model"]).dice.mean().unstack().round(3)
site.to_csv(OUT / "by_site.csv")
print("\nworst centres (U-Net 8 h):\n", site.sort_values("U-Net 8 h").head(8).to_string())

# ---- curves
cv = pd.concat([curves(r) for r in runs])
cv.to_csv(OUT / "curves.csv", index=False)
for r in runs:
    c = cv[cv.run == NAMES[r]]
    last = c.tail(10)
    print(f"\n{NAMES[r]}: {len(c)} epochs; last-10 mean train {last.train_loss.mean():.3f} val {last.val_loss.mean():.3f}"
          f" pseudoDice {last.pseudo_dice.mean():.3f}; first-10 pseudoDice {c.head(10).pseudo_dice.mean():.3f}")
    for q in (0.25, 0.5, 0.75):
        k = c.iloc[int(len(c) * q) - 5:int(len(c) * q) + 5]
        print(f"   at {q:.0%}: train {k.train_loss.mean():.3f} val {k.val_loss.mean():.3f} dice {k.pseudo_dice.mean():.3f}")

# ---- case candidates for the figure
m["d"] = m.dice_r - m.dice_u
m["mean"] = (m.dice_r + m.dice_u) / 2
m.to_csv(OUT / "paired_cases.csv", index=False)
cols = ["case", "split", "site_u", "gt_ml_u", "dice_u", "dice_r", "stage_u"]
print("\nlarge OOD good:\n", m[(m.split == "OOD") & (m.gt_ml_u > 20)].sort_values("mean").tail(3)[cols].to_string())
print("medium ID typical:\n", m[(m.split == "ID") & m.gt_ml_u.between(3, 15)].assign(
    k=lambda x: (x["mean"] - x["mean"].median()).abs()).sort_values("k").head(3)[cols].to_string())
print("small OOD:\n", m[(m.split == "OOD") & (m.gt_ml_u < 1)].sort_values("mean").iloc[[0, len(m[(m.split == 'OOD') & (m.gt_ml_u < 1)]) // 2, -1]][cols].to_string())
print("disagree:\n", m.reindex(m.d.abs().sort_values().index).tail(4)[cols].to_string())
print("worst overall:\n", m.sort_values("mean").head(4)[cols].to_string())
