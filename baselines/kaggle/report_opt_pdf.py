"""Builds the optimisation-round report as a PDF (same structure as the 18 Nov report).
py -3.10 kaggle/report_opt_pdf.py OUT.pdf   (run report_opt_analysis.py and report_figures.py first)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
R = HERE / "report_opt"
N = json.loads((R / "numbers.json").read_text(encoding="utf-8"))

# ---------- fonts (DejaVu has −, ×, ≥, ³, → which Helvetica lacks)
FD = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(FD / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(FD / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(FD / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(FD / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DVM", str(FD / "DejaVuSansMono.ttf")))
from reportlab.lib.fonts import addMapping
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-BI")

INK, MUTED, RULE, HEAD = colors.HexColor("#1f2328"), colors.HexColor("#59636e"), colors.HexColor("#d8dee4"), colors.HexColor("#f3f5f7")
st = {
    "title": ParagraphStyle("t", fontName="DV-B", fontSize=19, leading=24, textColor=INK, spaceAfter=4),
    "by": ParagraphStyle("b", fontName="DV", fontSize=9, leading=12, textColor=MUTED, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=13.5, leading=18, textColor=INK, spaceBefore=14, spaceAfter=5, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName="DV-B", fontSize=11, leading=15, textColor=INK, spaceBefore=9, spaceAfter=3, keepWithNext=1),
    "p": ParagraphStyle("p", fontName="DV", fontSize=9.2, leading=13.2, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
    "cap": ParagraphStyle("c", fontName="DV", fontSize=7.6, leading=10, textColor=MUTED, spaceBefore=2, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.2, leading=10.8, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="DV-B", fontSize=8.2, leading=10.8, textColor=INK),
}
W = A4[0] - 36 * mm


def P(t, s="p"):
    return Paragraph(t.replace("<code>", '<font face="DVM" size="8.4">').replace("</code>", "</font>"), st[s])


def H2(t):
    return P(t, "h2")


def H3(t):
    return P(t, "h3")


def bullets(items, kind="bullet"):
    return ListFlowable([ListItem(P(i), leftIndent=12, value=None) for i in items],
                        bulletType="1" if kind == "ordered" else "bullet", start=None if kind == "ordered" else "•",
                        leftIndent=14, bulletFontName="DV", bulletFontSize=8.5, spaceAfter=4)


def table(rows, widths=None, header=True):
    data = [[P(c, "cellh" if (header and i == 0) else "cell") for c in r] for i, r in enumerate(rows)]
    widths = widths or [W / len(rows[0])] * len(rows[0])
    t = Table(data, colWidths=[w * W for w in widths] if sum(widths) <= 1.01 else widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD))
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 7)]


def img(path, caption, width=W):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    return KeepTogether([Image(str(path), width=width, height=width * ih / iw), P(caption, "cap")])


# ---------- architecture diagram (from plans.json of both runs)
def arch_png(out):
    feats = [32, 64, 128, 256, 320, 320]
    size = [128, 64, 32, 16, 8, 4]
    blocks = [1, 3, 4, 6, 6, 6]
    bw, bh, step = 2.7, 0.7, 0.72
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.set_xlim(0, 15); ax.set_ylim(-1.0, 6.7); ax.axis("off")
    line = "#59636e"

    def box(x, y, title, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y - bh / 2), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8))
        ax.text(x + bw / 2, y + 0.11, title, ha="center", va="center", fontsize=7.4, color="#1f2328")
        ax.text(x + bw / 2, y - 0.17, sub, ha="center", va="center", fontsize=6.0, color="#59636e")

    for i, (f, s_) in enumerate(zip(feats, size)):
        y = 5.6 - i * 1.0
        xe = 0.3 + i * step
        box(xe, y, f"{f} ch · {s_}³", f"2 conv | {blocks[i]} res. block{'s' if blocks[i] > 1 else ''}", "#dbe9f6", "#1f6fb5")
        if i < 5:
            ax.annotate("", xy=(xe + step + 0.5, y - 1.0 + bh / 2), xytext=(xe + 0.5, y - bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color=line, lw=0.8))
            xd = 14.7 - bw - i * step
            box(xd, y, f"{f} ch · {s_}³", "2 conv | 1 conv", "#fbe3cc", "#d46a12")
            ax.annotate("", xy=(xd - 0.04, y), xytext=(xe + bw + 0.04, y),
                        arrowprops=dict(arrowstyle="-|>", color="#9aa4ae", lw=0.7, ls=(0, (3, 2))))
            ax.annotate("", xy=(xd + bw - 0.5, y - bh / 2), xytext=(xd + bw - 0.5 - step, y - 1.0 + bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color=line, lw=0.8))
    ax.text(0.3 + 5 * step + bw + 0.15, 0.6, "bottleneck", va="center", fontsize=7, color="#59636e")
    ax.text(0.3, 6.45, "Encoder  (downsample ×2 per level)", fontsize=8.2, color="#1f6fb5", weight="bold")
    ax.text(14.7, 6.45, "Decoder  (upsample ×2 per level)", fontsize=8.2, color="#d46a12", weight="bold", ha="right")
    ax.text(7.5, 5.82, "skip connections (dashed)", fontsize=7, color="#59636e", ha="center")
    ax.text(0.3, -0.45, "Input: 1 × 128³ T1 patch (1 mm)", fontsize=7.4, color="#1f2328")
    ax.text(14.7, -0.45, "Output: lesion / background per voxel", fontsize=7.4, color="#1f2328", ha="right")
    ax.text(7.5, -0.9, "Small text in each box: U-Net | ResEnc.   U-Net 31 M parameters, ResEnc 102 M.",
            fontsize=7.2, color="#59636e", ha="center")
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


arch_png(R / "chart_arch.png")

# ---------- numbers
ov = {(r["run"], r["split"]): r for r in N["overall"]}
f3 = lambda v: f"{v:.3f}"
f2 = lambda v: f"{v:.2f}"
pu, pr, pt, pc = N["unet: 8h -> opt"], N["resenc: 8h -> opt"], N["opt: unet -> resenc"], N["cnn -> opt-unet"]
cu, cr = N["curve:opt-unet"], N["curve:opt-resenc"]
bd = {(r["run"], r["split"], r["group"]): r for r in N["breakdown"]}
d = lambda run, sp, g: bd[(run, sp, g)]["dice"]
sg = lambda x: f"{x:+.3f}".replace("-", "−")

story = []
story += [P("Stroke lesion segmentation with nnU-Net 3D — optimised results", "title"),
          P("Nov 22, 2026 · med anas karim", "by")]

# ---- Summary
story += [H2("Summary"),
          P(f"A second training session of 9.75 hours, started from the 8-hour models, brings the 3D U-Net to "
            f"<b>Dice {f3(ov['opt-unet', 'ID']['dice'])} on new patients from known hospitals (ID) and "
            f"{f3(ov['opt-unet', 'OOD']['dice'])} on hospitals never seen (OOD)</b>, up from 0.606 / 0.655 after 8 hours "
            f"and 0.47 / 0.53 for our earlier 2.5D CNN."),
          bullets([
              f"<b>The optimisation round helped both models, on most patients.</b> U-Net {sg(pu['ID']['diff'])} ID / "
              f"{sg(pu['OOD']['diff'])} OOD, ResEnc {sg(pr['ID']['diff'])} / {sg(pr['OOD']['diff'])} Dice (paired Wilcoxon "
              f"p &lt; 0.001 for all four). About 7 patients in 10 improved. Lesion-wise F1 gained more: "
              f"{f2(pu['ID']['f1_a'])} → {f2(pu['ID']['f1_b'])} ID and {f2(pu['OOD']['f1_a'])} → {f2(pu['OOD']['f1_b'])} OOD for the U-Net.",
              f"<b>The two networks are still tied.</b> U-Net {f3(pt['ID']['a'])} / {f3(pt['OOD']['a'])} vs ResEnc "
              f"{f3(pt['ID']['b'])} / {f3(pt['OOD']['b'])} (p = {pt['ID']['p']:.2f} / {pt['OOD']['p']:.2f}). ResEnc gained a "
              f"little more (it started lower), but it is 3× bigger and each epoch is 1.3× slower.",
              f"<b>3D now beats 2.5D by {sg(pc['all']['diff'])} Dice</b> (95 % CI {sg(pc['all']['lo'])} to "
              f"{sg(pc['all']['hi'])}), and is better on {pc['all']['b_better']:.0%} of patients.",
              "<b>No drop on unseen hospitals.</b> OOD stays at or above ID in every lesion-size group, and every large OOD "
              "hospital improved.",
              f"<b>Not over-fitted, but close to the end of what this recipe gives.</b> Validation loss kept falling, but "
              f"the gap between validation and training loss grew from 0.017 to {cu['gap_last10']:.3f} and the "
              f"validation pseudo Dice flattens around 0.82.",
              f"<b>The hard cases did not improve:</b> acute strokes (&lt; 7 days, Dice "
              f"{f2(d('opt-unet', 'OOD', 'acute (< 7 d)'))}–{f2(d('opt-unet', 'ID', 'acute (< 7 d)'))}), tiny ID lesions "
              f"(&lt; 1 mL, {f2(d('opt-unet', 'ID', '< 1 mL'))}) and hospital R049 (0.34).",
          ])]

# ---- Data and split (unchanged)
story += [H2("Data and split"),
          P("We use <b>1,416 T1-weighted brain MRIs from 54 hospitals</b> (ATLAS v3 / ISLES'26), each with a lesion mask "
            "drawn by an expert. Hospital R032 (37 scans) was removed because its file headers are inconsistent."),
          P("The split is made <b>by hospital</b>, so we can measure whether the model works on a hospital it has never seen:")]
story += table([["Set", "Patients", "Hospitals", "Used for"],
                 ["Training", "903", "40", "learning the weights"],
                 ["ID validation", "226", "the same 40", "choosing the model, early checks (new patients, known hospitals)"],
                 ["OOD test", "287", "14 others", "final test on hospitals never seen in training"]],
                [0.18, 0.12, 0.15, 0.55])
story += [P("The 14 OOD hospitals were drawn at random (seed 0), with at most 60 patients each, so that no single large "
            "hospital makes up the whole test set. The ID split is stratified by hospital. The split is identical to the one "
            "used for the 2.5D CNN, the ML baselines and the 18 November report, so all numbers compare directly."),
          P("The lesion is tiny compared with the brain: about <b>1 % of brain voxels</b>, median 3.7 mL (ID) and 5.6 mL "
            "(OOD). This is why we measure Dice (overlap) and not accuracy, which would be 99 % for a model that predicts nothing.")]

# ---- Preprocessing (unchanged)
story += [H2("Preprocessing"),
          P("Preprocessing has two parts: data fixes we wrote ourselves, then nnU-Net's automatic preprocessing, which adapts "
            "itself to the dataset. It was done once and reused for every run in this report."),
          P("<b>Our data fixes</b> (<code>preprocessing/01_build_dataset.py</code>), found during data exploration:"),
          bullets([
              "<b>Remove hospital R032</b>: its voxel sizes are inconsistent, and 2 scans do not line up with their masks.",
              "<b>Clean the background of R029</b>: it was a tiny non-zero value instead of 0, which breaks the brain crop.",
              "<b>Make the masks strictly binary</b>: 41 masks stored \"1\" as 0.99999998. Every mask is thresholded at 0.5 "
              "and saved with the exact header of its T1, otherwise nnU-Net's spacing check fails.",
              "<b>Downsample 105 very high-resolution scans</b> (SOOP hospital, 0.25 mm voxels, up to 1,008 × 1,008 × 348) "
              "to 1 mm, with anti-aliasing. At full resolution one scan takes 1.3 GB of memory.",
              "<b>Same orientation for every scan</b>: all are read in RAS orientation (Right, Anterior, Superior)."],
              "ordered"),
          P("<b>nnU-Net's automatic preprocessing</b> (<code>nnUNetv2_plan_and_preprocess</code>):"),
          bullets([
              "<b>Fingerprint</b>: nnU-Net measures the voxel sizes, image sizes and intensities of the dataset and picks the "
              "settings from them.",
              "<b>Crop</b> each scan to the brain (the non-zero region).",
              "<b>Resample to 1 × 1 × 1 mm</b> (the median spacing): images with cubic interpolation, masks with linear "
              "interpolation then threshold.",
              "<b>Normalise intensities</b> with a z-score per scan: (value − mean) / standard deviation. MRI has no fixed "
              "intensity scale, so this puts all scanners on the same scale.",
              "<b>Plan the network</b> for the GPU memory: patch size 128 × 128 × 128 voxels, batch of 2, 6 resolution levels.",
              "<b>Save</b> the 1,129 training cases as compressed arrays: 6.5 GB, 43 minutes on Kaggle's CPU."], "ordered"),
          P("<b>Where it ran.</b> The laptop (4 GB GPU, 16 GB RAM) is too small for 3D nnU-Net. Everything ran on Kaggle, with "
            "2 × NVIDIA T4 GPUs (16 GB each) and 12 h sessions, driven from the laptop by scripts (<code>kaggle/run.py</code>, "
            "<code>kaggle/launch_opt.py</code>) that upload the data, launch the jobs, download the results and log each run "
            "to MLflow.")]

# ---- The two models
story += [H2("The two models"),
          P("Both are 3D U-Nets with the same shape, planned by nnU-Net; they differ only in what each level of the encoder "
            "contains. Unlike the 2.5D CNN, they see the scan in 3D (a 12.8 cm cube at a time), so they use the context above "
            "and below each slice."),
          img(R / "chart_arch.png", "Architecture from the plans.json of each run · parameter counts from the saved checkpoints"),
          bullets([
              "<b>Encoder</b> (left): shrinks the image level by level and extracts features: edges first, then shapes, then "
              "\"this looks like a lesion\".",
              "<b>Decoder</b> (right): enlarges back to full size and decides, voxel by voxel, lesion or not. Skip connections "
              "give it the fine details the encoder had at each size.",
              "<b>Residual blocks</b> (ResEnc): each block adds its input to its output, so information and gradients can pass "
              "straight through. This lets a much deeper encoder train well; it is the idea behind ResNet.",
              "<b>Common to both</b>: instance normalisation and leaky ReLU after every convolution; the output is a lesion "
              "probability per voxel (softmax over lesion / background)."])]

# ---- Training setup
story += [H2("Training setup"),
          P("Both models were trained in <b>two Kaggle sessions</b>: the 8-hour session of the first report, then an "
            "optimisation session of 9.75 hours that resumed from its last checkpoint. The nnU-Net recipe below is the same "
            "for both models and both sessions, except where the second table says otherwise.")]
story += table([["Setting", "Value"],
                 ["Loss", "Dice loss + cross-entropy, also applied at 4 lower resolutions (deep supervision)"],
                 ["Optimiser", "SGD with Nesterov momentum 0.99, weight decay 3 × 10⁻⁵"],
                 ["Learning rate", "polynomial decay to 0: lr × (1 − epoch / last epoch)^0.9"],
                 ["Epoch", "250 training batches + validation batches (50, then 25)"],
                 ["Batch", "2 patches of 128 × 128 × 128 voxels (12.8 × 12.8 × 12.8 cm)"],
                 ["Augmentation (on the fly)", "rotation, scaling, mirroring, Gaussian noise and blur, brightness, contrast, "
                                               "gamma, simulated low resolution"],
                 ["Precision", "mixed (float16), to fit in memory and run faster"],
                 ["Model kept", "the final checkpoint (nnU-Net does no early stopping)"],
                 ["Time budget", "the trainer measures the epoch time and sets the number of epochs to fit the budget, so "
                                 "the learning rate still decays to 0 on schedule"]], [0.27, 0.73])
story += [H3("What changed in the optimisation session"),
          P("The first report found both models under-trained, so the second session trains them longer. Four more settings "
            "were changed at the same time:")]
story += table([["Setting", "Session 1 (8 h)", "Session 2 (optimisation, 9.75 h)"],
                 ["Start", "random weights", "the session-1 checkpoint (weights and optimiser state)"],
                 ["Learning rate", "0.01 → 0", "warm restart: rises to 0.005 over 5 epochs, then decays to 0"],
                 ["Patches forced to contain lesion", "1 in 3 (33 %, nnU-Net default)", "1 in 2 (50 %)"],
                 ["Validation batches per epoch", "50", "25 (more time left for training)"],
                 ["Test-time augmentation", "off", "on: each scan is also predicted mirrored, and the predictions averaged"],
                 ["Time budget", "8 h", "9.75 h (set from a 3-epoch smoke run that timed the TTA predictions)"]],
                [0.27, 0.27, 0.46])
story += table([["", "U-Net", "ResEnc U-Net"],
                 ["Epochs in session 1 / session 2", f"152 / {cu['new_epochs']}", f"94 / {cr['new_epochs']}"],
                 ["Total epochs", f"{cu['end'] + 1}", f"{cr['end'] + 1}"],
                 ["Time per epoch (session 2)", f"{cu['epoch_s_new']:.0f} s", f"{cr['epoch_s_new']:.0f} s"],
                 ["Session 2 total (setup + training + ID validation + OOD prediction, with TTA)",
                  "10 h 32 min", "10 h 38 min"]], [0.5, 0.25, 0.25])
story += [P("Because five settings changed together, this round shows that the combination helps; it does not tell which "
            "part of the gain comes from the longer training, the restart, the extra lesion patches or the TTA. The "
            "second sessions of the two models ran in parallel on 21 November.")]

# ---- Results
story += [H2("Results"),
          P(f"The optimised 3D U-Net is the best model: <b>Dice {f3(ov['opt-unet', 'ID']['dice'])} ID and "
            f"{f3(ov['opt-unet', 'OOD']['dice'])} OOD</b>, {sg(pc['ID']['diff'])} / {sg(pc['OOD']['diff'])} over the 2.5D CNN. "
            f"The optimised ResEnc is statistically tied with it."),
          img(R / "chart_overall.png", "Per-case metrics of each run (nnunet_validation_metrics_cases.csv; CNN: "
              "cnn_pretrained_freeze-none_cases.csv) · bar = mean Dice, whisker = 95 % bootstrap CI · 225 ID + 287 OOD "
              "patients with a lesion"),
          P("<b>Paired comparisons</b> (the same patients scored by both models; CI = 95 % bootstrap interval of the mean "
            "difference):")]
rng = lambda x: f"{x['a']:.3f} → {x['b']:.3f} ({sg(x['diff'])}, CI {sg(x['lo'])} to {sg(x['hi'])})"
story += table([["Comparison", "ID Dice", "OOD Dice", "Better on"],
                ["U-Net: 8 h → optimised", rng(pu["ID"]), rng(pu["OOD"]), f"{pu['all']['b_better']:.0%} of patients"],
                ["ResEnc: 8 h → optimised", rng(pr["ID"]), rng(pr["OOD"]), f"{pr['all']['b_better']:.0%}"],
                ["Optimised: U-Net → ResEnc", f"{sg(pt['ID']['diff'])} (p = {pt['ID']['p']:.2f})",
                 f"{sg(pt['OOD']['diff'])} (p = {pt['OOD']['p']:.2f})", f"{pt['all']['b_better']:.0%}"],
                ["2.5D CNN → optimised U-Net", rng(pc["ID"]), rng(pc["OOD"]), f"{pc['all']['b_better']:.0%}"]],
               [0.25, 0.29, 0.29, 0.17])
ou, oi = ov["opt-unet", "OOD"], ov["opt-unet", "ID"]
fu, fi = ov["final-unet", "OOD"], ov["final-unet", "ID"]
story += [img(R / "chart_change.png", "Change in Dice per patient, optimised minus 8 h, sorted · ID and OOD together · "
              "patients with the same Dice in both runs (mostly both 0) count as neither"),
          P(f"The gain is spread over many patients rather than a few big rescues, but a minority got worse, some by more than "
            f"0.2 Dice. Other metrics for the optimised U-Net (ID / OOD, 8 h in brackets): median border distance HD95 "
            f"{oi['hd95_med']:.1f} / {ou['hd95_med']:.1f} mm ({fi['hd95_med']:.1f} / {fu['hd95_med']:.1f}), mean volume error "
            f"{oi['avd']:.1f} / {ou['avd']:.1f} mL ({fi['avd']:.1f} / {fu['avd']:.1f}), lesion-wise F1 {oi['f1']:.2f} / "
            f"{ou['f1']:.2f} ({fi['f1']:.2f} / {fu['f1']:.2f}). The lesion-wise F1 gain means the model now finds separate "
            f"lesions more reliably. ResEnc stays lower on lesion-wise F1 ({ov['opt-resenc', 'ID']['f1']:.2f} / "
            f"{ov['opt-resenc', 'OOD']['f1']:.2f}).")]

story += [H3("By lesion size"),
          P("Lesion size is still the strongest driver of Dice. The optimisation round helped most on small and medium OOD "
            f"lesions (&lt; 1 mL: {f2(d('final-unet', 'OOD', '< 1 mL'))} → {f2(d('opt-unet', 'OOD', '< 1 mL'))}; 1–10 mL: "
            f"{f2(d('final-unet', 'OOD', '1-10 mL'))} → {f2(d('opt-unet', 'OOD', '1-10 mL'))}). Tiny ID lesions did not move "
            f"({f2(d('final-unet', 'ID', '< 1 mL'))} → {f2(d('opt-unet', 'ID', '< 1 mL'))})."),
          img(R / "chart_size.png", "Per-case metrics, lesion size = expert lesion volume · 2.5D CNN (full fine-tune), 3D "
              "U-Net 8 h, and both optimised 3D models"),
          P("OOD ≥ ID in every size group for every model: the higher OOD score is not only due to bigger lesions, and there "
            "is no sign of a drop on new hospitals.")]

stages = [("acute (< 7 d)", "acute (&lt; 7 d)", "12 / 26"), ("subacute (7-180 d)", "subacute (7–180 d)", "67 / 8"),
          ("chronic (> 180 d)", "chronic (&gt; 180 d)", "88 / 224"), ("unknown", "unknown", "58 / 29")]
story += [H3("By time since the stroke"),
          P(f"Acute strokes remain the weak point and barely changed: under 7 days, the optimised U-Net reaches "
            f"{f2(d('opt-unet', 'ID', 'acute (< 7 d)'))} ID and {f2(d('opt-unet', 'OOD', 'acute (< 7 d)'))} OOD.")]
story += table([["Stage (days after stroke)", "Patients ID / OOD", "U-Net Dice ID: 8 h → opt", "U-Net Dice OOD: 8 h → opt"]] +
               [[lab, n, f"{f2(d('final-unet', 'ID', k))} → {f2(d('opt-unet', 'ID', k))}",
                 f"{f2(d('final-unet', 'OOD', k))} → {f2(d('opt-unet', 'OOD', k))}"] for k, lab, n in stages],
               [0.28, 0.2, 0.26, 0.26])
story += [P("The extra training mostly improved lesions the model already found (chronic and subacute). On T1 MRI an acute "
            "lesion is still swelling and barely darker than healthy tissue, and acute scans are rare (87 of 1,453, 6 %). "
            "The subacute OOD group has only 8 patients, so its jump to 0.83 is not reliable.")]

story += [H3("By hospital"),
          P("The worst hospital is still <b>R049</b> (OOD, 24 patients, Dice 0.34, unchanged): 23 of its 24 patients are acute, "
            "its lesions are small (median 0.8 mL) and its scans have a lower resolution (1.5 mm slices). In ID, <b>R009</b> "
            "(23 patients, small, partly acute lesions) rose from 0.41 to 0.46. Every large OOD hospital improved: R047 "
            "(48 patients) 0.68 → 0.71, R048 (44) 0.70 → 0.73, R005 (37) 0.63 → 0.68, R027 (32) 0.70 → 0.73. The best hospitals "
            "with at least 3 patients reach 0.85–0.89 (R002, R004, R057); they mostly have large chronic lesions.")]

# ---- What the models draw
story += [H2("What the models draw"),
          P("Same six patients as in the first report, now with the optimised models. Each row is one patient, shown on the "
            "axial slice where the expert lesion is largest: the T1 MRI, the expert mask, then the masks drawn by the "
            "optimised U-Net and ResEnc, with each one's Dice for the whole 3D scan and, in brackets, its Dice after 8 hours. "
            "Image orientation is radiological (the patient's left on the right)."),
          P("<b>Where it works.</b>"),
          bullets([
              "<b>r003s005</b> (unseen hospital, 162 mL chronic stroke): both trace the lesion almost exactly, Dice 0.93 / 0.94, "
              "as after 8 hours.",
              "<b>r058s059</b> (known hospital, 6 mL): the main lesion is found by both, but the small separate spots of the "
              "expert mask are still missed. This patient is one of those that got worse (0.60 / 0.61, from 0.65 / 0.72).",
              "<b>r047s015</b> (unseen hospital, 0.3 mL in the brainstem): this tiny lesion is still found by both "
              "(0.57 / 0.54), which the 2.5D CNN usually could not do."]),
          img(R / "cases_good.png", "Three patients where both models work: T1 MRI, expert mask, optimised U-Net mask and "
              "optimised ResEnc mask (8 h Dice in brackets)"),
          P("<b>Where it fails, and what changed.</b>"),
          bullets([
              "<b>r009s040</b> (known hospital, 11 mL in the cerebellum): after 8 hours ResEnc missed it almost completely "
              "(0.02). After the optimisation round it finds it (0.65), and the U-Net improves from 0.60 to 0.73. Both draw a "
              "smoother outline than the expert's irregular border.",
              "<b>r047s016</b> (unseen hospital, 5 mL, two lesions): the U-Net keeps 0.77. On this slice it finds the back "
              "lesion and part of the front one, plus a small spot the expert did not draw. ResEnc got worse (0.23 → 0.12): "
              "on this slice it marks only that false spot.",
              "<b>r049s010</b> (R049, acute, 0.4 mL, low-resolution scan): both still miss it (Dice 0). On this blurry scan the "
              "lesion is barely visible; more training does not fix this."]),
          img(R / "cases_hard.png", "Three patients where at least one model fails: T1 MRI, expert mask, optimised U-Net mask "
              "and optimised ResEnc mask (8 h Dice in brackets)"),
          P("All 12 masks in these figures were checked: recomputing the Dice from the mask files gives exactly the values in "
            "the tables.")]

# ---- Under / overfitting
story += [H2("Underfitting or overfitting?"),
          P("<b>Still not over-fitted, but the models are close to the end of what this recipe gives.</b> Overfitting would "
            "show as a validation loss that rises while the training loss keeps falling. Here the validation loss still fell "
            "over the second session, but more slowly than the training loss."),
          img(R / "chart_curves.png", "nnU-Net training logs (training_log_*.txt) of both sessions, opt-unet and opt-resenc · "
              "thin lines = per epoch, thick lines = 7-epoch moving average · dashed line = start of the optimisation session"),
          P("Three signs:"),
          bullets([
              f"<b>Validation loss still improved.</b> Mean of the last 10 epochs: {cu['val_last10_old']:.3f} → "
              f"{cu['val_last10']:.3f} for the U-Net and {cr['val_last10_old']:.3f} → {cr['val_last10']:.3f} for ResEnc, from "
              f"the end of session 1 to the end of session 2. No overfitting yet.".replace("-0", "−0"),
              f"<b>The gap opened.</b> Validation minus training loss over the last 10 epochs went from 0.017 to "
              f"{cu['gap_last10']:.3f} (U-Net) and from 0.034 to {cr['gap_last10']:.3f} (ResEnc). The models now learn the "
              f"training set faster than they improve on new patients: the first sign that more epochs will bring less.",
              f"<b>Pseudo Dice is flattening.</b> The U-Net's validation pseudo Dice was {cu['pd_last10_old']:.2f} at the end of "
              f"session 1 and {cu['pd_last10']:.2f} at the end of session 2. It dipped after the restart (the learning rate "
              f"jumps back up, which is expected) and only recovered as the learning rate decayed."]),
          P("So the first report's diagnosis (under-trained) was right, and training longer gave +0.01 to +0.03 Dice. Another "
            "session of the same kind would probably give less; the next gains have to come from elsewhere.")]

# ---- How to improve
story += [H2("How to improve the models"),
          P("Training longer, the first lever of the last report, is now done. The list below is ranked by expected gain for the "
            "GPU time it costs. The gains are estimates, not measured here."),
          bullets([
              "<b>Ensemble the two optimised models</b>: average the U-Net and ResEnc probabilities. Both checkpoints exist, so "
              "this needs only a prediction run (about 1.5 h with TTA), no training. The two models are equal on average but "
              "each is better on half the patients, which is where ensembles help most.",
              "<b>Measure what the TTA alone gives</b>: predict with the 8-hour U-Net again, with TTA on (prediction only, "
              "about 45 min). This splits the +0.02 between test-time augmentation and extra training, and says whether a "
              "third training session is worth it.",
              "<b>Work on acute strokes and tiny lesions</b>, where Dice is lowest (0.33–0.46) and did not move. Options: sample "
              "acute scans and small lesions more often, and evaluate R049's low-resolution scans separately. On T1 alone an "
              "acute stroke is barely visible; other centres use diffusion MRI (DWI), which this dataset does not include.",
              "<b>5-fold cross-validation and an ensemble of the 5 models</b> (the nnU-Net standard). More reliable and usually "
              "a little better, but 5× the GPU time (about 50 h).",
              "<b>Test the OOD result with other held-out hospitals</b> (leave-hospitals-out cross-validation). One split can "
              "be lucky; several would confirm that there is no drop on new hospitals.",
              "<b>Do not simply train the same recipe longer.</b> The curves show diminishing returns."], "ordered"),
          P("<b>GPU quota.</b> Kaggle reports 21.4 h of GPU used against a weekly allowance of 6 h (the account limit is lower "
            "than the 30 h assumed in the first report). The running sessions were not stopped at the limit, but a new "
            "session may be refused until the quota refreshes on 28 November 2026.")]

# ---- Glossary
story += [H2("Glossary and presentation notes"),
          P("<b>If you are asked…</b>"),
          bullets([
              "<i>What changed in the optimisation round?</i> The models resumed from their 8-hour checkpoints with a warm "
              "learning-rate restart (0.005), more lesion patches (50 %), mirror TTA on, and 9.75 h more training. All changed "
              "together, so the gain cannot be split between them.",
              "<i>Is +0.02 Dice meaningful?</i> It is small but consistent: about 7 in 10 patients improved, the paired test "
              "gives p &lt; 0.001, and every large OOD hospital improved.",
              "<i>Why is OOD better than ID?</i> The OOD hospitals have bigger lesions (median 5.6 vs 3.7 mL) and 78 % chronic "
              "strokes; big chronic lesions are the easiest. Within each lesion-size group OOD is still ≥ ID, so there is no "
              "sign of a drop on new hospitals — but this is one split only.",
              "<i>Why did the bigger model not win?</i> In a fixed time it sees less data (219 vs 317 epochs in total). It "
              "caught up a little but is still tied, at 3× the parameters.",
              "<i>Was the model chosen on the test set?</i> No. The settings of the optimisation round came from the training "
              "curves of the first round; the OOD hospitals were used only for the final numbers.",
              "<i>Are the metrics right?</i> The Dice of the 12 predictions in the figures was recomputed from the mask files "
              "and matches the pipeline exactly."]),
          P("<b>Terms</b>")]
story += table([["Term", "Meaning"],
                 ["Dice", "overlap between predicted and expert lesion: 2 × overlap / (predicted + true). 0 = none, 1 = perfect"],
                 ["HD95", "distance between the predicted and true lesion borders, in mm, ignoring the worst 5 % of points; "
                          "lower is better"],
                 ["Lesion-wise F1", "counts lesions instead of voxels: a lesion is found if the prediction touches it; combines "
                                    "found lesions and false alarms"],
                 ["ID / OOD", "in-distribution (hospitals seen in training) / out-of-distribution (hospitals never seen)"],
                 ["Pseudo Dice", "Dice that nnU-Net computes on validation patches during training; higher than the real Dice "
                                 "on whole scans, used only to follow training"],
                 ["Epoch", "here, 250 batches of 2 patches"],
                 ["Warm restart", "resuming a trained model with the learning rate raised again, then decayed to 0, so it can "
                                  "leave the point where the first schedule stopped"],
                 ["Warm-up", "raising the learning rate gradually over the first epochs, to avoid a shock to trained weights"],
                 ["Foreground oversampling", "the share of training patches forced to contain lesion"],
                 ["Underfitting", "the model has not learned enough yet: training and validation errors are both still falling"],
                 ["Overfitting", "the model memorises the training set: training error falls while validation error rises"],
                 ["Deep supervision", "the loss is also computed on the decoder's lower-resolution outputs, which helps the deep "
                                      "layers learn"],
                 ["Instance norm", "rescales each feature map of each scan to mean 0, std 1; works with a batch of only 2"],
                 ["Leaky ReLU", "activation: x if x &gt; 0, else 0.01 x"],
                 ["Residual block", "two convolutions plus a shortcut that adds the input to the output, so information and "
                                    "gradients can skip the block"],
                 ["Test-time augmentation (TTA)", "predicting the scan and its mirrored copies and averaging them"]],
                [0.25, 0.75])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "Stroke lesion segmentation with nnU-Net 3D — optimised results")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))
    canvas.restoreState()


out = sys.argv[1] if len(sys.argv) > 1 else str(R / "report.pdf")
SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=17 * mm,
                  title="Stroke lesion segmentation with nnU-Net 3D — optimised results",
                  author="med anas karim").build(story, onFirstPage=footer, onLaterPages=footer)
print("written", out)
