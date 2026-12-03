"""Numbers + charts for the opt-round report. py -3.10 kaggle/report_opt_analysis.py
Writes kaggle/report_opt/{numbers.json, *.png, *.csv}."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "report_opt"
OUT.mkdir(exist_ok=True)
CNN_CSV = HERE.parent / "outputs" / "fast_results" / "cnn_pretrained_freeze-none_cases.csv"
NAMES = {"cnn": "2.5D CNN", "test": "U-Net 1.5 h", "final-unet": "U-Net 8 h", "final-resenc": "ResEnc 8 h",
         "opt-unet": "U-Net 8 h + opt", "opt-resenc": "ResEnc 8 h + opt"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
COL = {"cnn": "#a3acb6", "test": "#c9b8e8", "final-unet": "#8fb8de", "final-resenc": "#f2b880",
       "opt-unet": "#1f6fb5", "opt-resenc": "#d46a12"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
N = {}


def cases(run):
    f = CNN_CSV if run == "cnn" else next((RUNS / run / "output").rglob("nnunet_validation_metrics_cases.csv"))
    d = pd.read_csv(f)
    if run == "cnn":   # CNN file has no site / size / stage columns: take them from the nnU-Net case list
        ref = pd.read_csv(next((RUNS / "final-unet" / "output").rglob("nnunet_validation_metrics_cases.csv")))
        d = d.merge(ref[["case", "split", "site", "lesion_size", "stage"]], on=["case", "split"], how="inner")
    return d[d.gt_ml > 0]


def summary(run):
    return json.loads((RUNS / run / "output" / "nnunet" / "run_summary.json").read_text(encoding="utf-8-sig"))


def curves(run):
    txt = "\n".join(f.read_text(encoding="utf-8", errors="ignore")
                    for f in sorted((RUNS / run / "output").rglob("training_log_*.txt")))
    parts = re.split(r"^.*?Epoch (\d+)\s*$", txt, flags=re.M)
    rows = {}
    for ep, b in zip(parts[1::2], parts[2::2]):
        g = lambda p: (float(m.group(1)) if (m := re.search(p, b)) else np.nan)
        r = {"epoch": int(ep), "lr": g(r"Current learning rate: ([\d.e+-]+)"), "train_loss": g(r"train_loss (-?[\d.]+)"),
             "val_loss": g(r"val_loss (-?[\d.]+)"), "pseudo_dice": g(r"Pseudo dice \[(?:np\.float32\()?([\d.]+)"),
             "epoch_time_s": g(r"Epoch time: ([\d.]+) s")}
        if not np.isnan(r["train_loss"]):
            rows[r["epoch"]] = r          # a resumed log repeats no epoch, but keep the last copy if it does
    return pd.DataFrame(rows.values()).sort_values("epoch")


def boot(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, (n, len(x))).mean(1), [2.5, 97.5])


runs = ["cnn", "test", "final-unet", "final-resenc", "opt-unet", "opt-resenc"]
C = {r: cases(r) for r in runs}

# ---- overall
ov = []
for r in runs:
    for sp in ("ID", "OOD"):
        e = C[r][C[r].split == sp]
        lo, hi = boot(e.dice.values)
        ov.append({"run": r, "split": sp, "n": len(e), "dice": e.dice.mean(), "lo": lo, "hi": hi,
                   "median": e.dice.median(), "f1": e.lesion_f1.mean(), "hd95_med": e.hd95_mm.median(),
                   "avd": e.abs_vol_diff_ml.mean()})
OV = pd.DataFrame(ov)
OV.to_csv(OUT / "overall.csv", index=False)
print(OV.round(3).to_string())
N["overall"] = OV.round(4).to_dict("records")


# ---- paired comparisons
def paired(a, b, label):
    m = C[a].merge(C[b], on=["case", "split"], suffixes=("_a", "_b"))
    res = {}
    for sp in ("ID", "OOD", "all"):
        d = m if sp == "all" else m[m.split == sp]
        diff = (d.dice_b - d.dice_a).values
        lo, hi = boot(diff)
        res[sp] = {"n": len(d), "a": d.dice_a.mean(), "b": d.dice_b.mean(), "diff": diff.mean(), "lo": lo, "hi": hi,
                   "p": stats.wilcoxon(d.dice_b, d.dice_a).pvalue, "b_better": float((diff > 0).mean()),
                   "f1_a": d.lesion_f1_a.mean(), "f1_b": d.lesion_f1_b.mean()}
        print(f"{label:28} {sp:4} n={len(d)} {res[sp]['a']:.3f} -> {res[sp]['b']:.3f}  diff {diff.mean():+.3f} "
              f"[{lo:+.3f},{hi:+.3f}] p={res[sp]['p']:.4f}  better in {res[sp]['b_better']:.0%}")
    N[label] = res


paired("final-unet", "opt-unet", "unet: 8h -> opt")
paired("final-resenc", "opt-resenc", "resenc: 8h -> opt")
paired("opt-unet", "opt-resenc", "opt: unet -> resenc")
paired("cnn", "opt-unet", "cnn -> opt-unet")

# ---- breakdown
rows = []
for r in runs:
    for sp in ("ID", "OOD"):
        e = C[r][C[r].split == sp]
        for key in ("lesion_size", "stage"):
            for g, x in e.groupby(key):
                rows.append({"run": r, "split": sp, "key": key, "group": g, "n": len(x), "dice": x.dice.mean()})
B = pd.DataFrame(rows)
B.to_csv(OUT / "breakdown.csv", index=False)
print(B.pivot_table(index=["key", "split", "group"], columns="run", values="dice").round(3)[runs].to_string())
N["breakdown"] = B.round(4).to_dict("records")

site = pd.concat([C[r].assign(run=r) for r in runs]).groupby(["split", "site", "run"]).dice.agg(["mean", "size"])
S = site["mean"].unstack()[runs]
S["n"] = site["size"].unstack()["opt-unet"]
S.round(3).to_csv(OUT / "by_site.csv")
print("\nby site, sorted by opt-unet:\n", S.sort_values("opt-unet").round(3).to_string())

# ---- run facts
for r in ("final-unet", "final-resenc", "opt-unet", "opt-resenc"):
    js = summary(r)
    N[f"run:{r}"] = {k: js.get(k) for k in ("minutes", "epochs", "train_end_min", "val_end_min", "ood_minutes")} | {
        "epoch_s": float(np.mean(js["epoch_time_s"]))}
    print(r, N[f"run:{r}"])

# ---- curves
CV = {r: curves(r) for r in ("final-unet", "final-resenc", "opt-unet", "opt-resenc")}
for r in ("opt-unet", "opt-resenc"):
    c = CV[r]
    start = CV[r.replace("opt", "final")].epoch.max() + 1
    new, old = c[c.epoch >= start], c[c.epoch < start]
    last = c.tail(10)
    N[f"curve:{r}"] = {"start": int(start), "end": int(c.epoch.max()), "new_epochs": len(new),
                       "gap_last10": float((last.val_loss - last.train_loss).mean()),
                       "pd_last10_old": float(old.tail(10).pseudo_dice.mean()),
                       "pd_last10": float(last.pseudo_dice.mean()),
                       "train_last10_old": float(old.tail(10).train_loss.mean()), "train_last10": float(last.train_loss.mean()),
                       "val_last10_old": float(old.tail(10).val_loss.mean()), "val_last10": float(last.val_loss.mean()),
                       "lr_max_new": float(new.lr.max()), "epoch_s_new": float(new.epoch_time_s.mean())}
    q = [new.iloc[int(len(new) * f) - 5:int(len(new) * f) + 5].pseudo_dice.mean() for f in (0.25, 0.5, 0.75)]
    N[f"curve:{r}"]["pd_quartiles_new"] = [float(v) for v in q]
    print(r, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in N[f"curve:{r}"].items()})
pd.concat([c.assign(run=r) for r, c in CV.items()]).to_csv(OUT / "curves.csv", index=False)

# ======================= charts =======================
# 1. overall Dice with 95 % CI
fig, ax = plt.subplots(figsize=(7.2, 3.1))
order = runs
w = 0.38
for i, sp in enumerate(("ID", "OOD")):
    d = OV[OV.split == sp].set_index("run").loc[order]
    x = np.arange(len(order)) + (i - 0.5) * w
    bars = ax.bar(x, d.dice, w * 0.92, color=[COL[r] for r in order], edgecolor="white",
                  hatch=None if sp == "ID" else "////", linewidth=0)
    ax.errorbar(x, d.dice, yerr=[d.dice - d.lo, d.hi - d.dice], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for xi, v in zip(x, d.dice):
        ax.text(xi, v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, color=INK)
ax.set_xticks(np.arange(len(order)), [NAMES[r].replace(" + opt", "\n+ opt") for r in order], fontsize=8)
ax.set_ylim(0, 0.85)
ax.set_ylabel("mean Dice (95 % CI)")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="#bbbbbb", label="ID (known hospitals, n = 225)"),
                   Patch(facecolor="#bbbbbb", hatch="////", edgecolor="white", label="OOD (unseen hospitals, n = 287)")],
          frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "chart_overall.png", dpi=200, facecolor="white")
plt.close(fig)

# 2. by lesion size: CNN vs U-Net 8 h vs U-Net opt (vs ResEnc opt)
sizes = ["< 1 mL", "1-10 mL", "10-50 mL", "> 50 mL"]
sel = ["cnn", "final-unet", "opt-unet", "opt-resenc"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, sp in zip(axes, ("ID", "OOD")):
    d = B[(B.key == "lesion_size") & (B.split == sp)]
    w = 0.2
    for j, r in enumerate(sel):
        v = d[d.run == r].set_index("group").reindex(sizes)
        x = np.arange(len(sizes)) + (j - 1.5) * w
        ax.bar(x, v.dice, w * 0.92, color=COL[r], label=NAMES[r], linewidth=0)
        for xi, val in zip(x, v.dice):
            ax.text(xi, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=6, color=INK, rotation=90)
    ns = d[d.run == "opt-unet"].set_index("group").reindex(sizes).n
    ax.set_xticks(np.arange(len(sizes)), [f"{s}\n(n = {n})" for s, n in zip(sizes, ns)], fontsize=7.5)
    ax.set_title(f"{sp} — {'known' if sp == 'ID' else 'unseen'} hospitals", fontsize=9, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.05)
axes[0].set_ylabel("mean Dice")
axes[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "chart_size.png", dpi=200, facecolor="white")
plt.close(fig)

# 3. training curves over both sessions
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col")
for col, r in enumerate(("opt-unet", "opt-resenc")):
    c = CV[r]
    start = N[f"curve:{r}"]["start"]
    sm = lambda s: s.rolling(7, center=True, min_periods=1).mean()
    ax = axes[0, col]
    ax.plot(c.epoch, c.train_loss, color="#8fb8de", lw=0.6, alpha=0.6)
    ax.plot(c.epoch, c.val_loss, color="#f2b880", lw=0.6, alpha=0.6)
    ax.plot(c.epoch, sm(c.train_loss), color="#1f6fb5", lw=1.4, label="training loss")
    ax.plot(c.epoch, sm(c.val_loss), color="#d46a12", lw=1.4, label="validation loss")
    ax.set_title(("U-Net" if r == "opt-unet" else "ResEnc U-Net") + f" — {c.epoch.max() + 1} epochs in 2 sessions",
                 fontsize=9, color=INK, loc="left")
    ax.set_ylim(-0.75, 0.0)
    ax2 = axes[1, col]
    ax2.plot(c.epoch, c.pseudo_dice, color="#b5c7a5", lw=0.6, alpha=0.7)
    ax2.plot(c.epoch, sm(c.pseudo_dice), color="#3d7a2c", lw=1.4, label="validation pseudo Dice")
    ax2.set_ylim(0.5, 0.9)
    ax2.set_xlabel("epoch")
    for a in (ax, ax2):
        a.axvline(start, color=MUTED, lw=0.8, ls="--")
        a.yaxis.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
    ax.text(start + 3, -0.05, "opt session\nstarts", fontsize=7, color=MUTED, va="top")
    if col == 0:
        ax.set_ylabel("loss (Dice + CE)")
        ax2.set_ylabel("pseudo Dice")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax2.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "chart_curves.png", dpi=200, facecolor="white")
plt.close(fig)

# 4. per-case change 8 h -> opt (U-Net), sorted
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
for ax, (a, b, t) in zip(axes, (("final-unet", "opt-unet", "U-Net"), ("final-resenc", "opt-resenc", "ResEnc U-Net"))):
    m = C[a].merge(C[b], on=["case", "split"], suffixes=("_a", "_b"))
    d = np.sort((m.dice_b - m.dice_a).values)
    ax.bar(np.arange(len(d)), d, 1.0, color=np.where(d > 0, "#1f6fb5", "#d46a12"), linewidth=0)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_title(f"{t}: {np.mean(d > 0):.0%} of patients better, {np.mean(d < 0):.0%} worse",
                 fontsize=8.5, color=INK, loc="left")
    ax.set_xticks([])
    ax.set_xlabel(f"{len(d)} patients, sorted by change")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.8, 0.8)
axes[0].set_ylabel("Dice change (opt − 8 h)")
fig.tight_layout()
fig.savefig(OUT / "chart_change.png", dpi=200, facecolor="white")
plt.close(fig)

(OUT / "numbers.json").write_text(json.dumps(N, indent=1, default=float), encoding="utf-8")
print("written", OUT)
