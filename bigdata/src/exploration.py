"""Étape 4 : exploration de la table de voxels avec Spark SQL.

- déséquilibre des classes (blocs sains / lésion), global et par patient
- taille des lésions
- distribution des intensités, en particulier les écarts entre centres
  (ces écarts justifient la normalisation par patient de l'étape 5)

Seuls des agrégats (quelques centaines de lignes au plus) sont ramenés côté driver.
Les figures vont dans reports/figures, les tableaux dans reports/.

Usage : python -m src.exploration
"""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from src import config

log = config.get_logger("exploration")

# couleurs (palette de référence, slots 1 à 3) et encres de texte
BLEU, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXTE, TEXTE_2, GRILLE = "#191919", "#666666", "#e5e5e5"
CENTRES_HISTO = 3          # au plus 3 centres superposés sur un même histogramme
LARGEUR_BIN_LOG = 0.04     # largeur des classes sur log10(intensité)
LARGEUR_BIN_Z = 0.1        # largeur des classes sur le z-score
Z_MAX = 5.0


def style_axes(ax) -> None:
    """Axes discrets : grille légère, pas de cadre haut et droit."""
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(TEXTE_2)
    ax.tick_params(colors=TEXTE_2, labelcolor=TEXTE)
    ax.grid(axis="y", color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)


def enregistrer_vues(spark) -> None:
    spark.read.parquet(str(config.VOXELS_DIR)).createOrReplaceTempView("voxels")
    spark.read.parquet(str(config.PATIENTS_DIR)).createOrReplaceTempView("patients")
    # blocs de cerveau : ceux qui servent aux statistiques d'intensité
    spark.sql(f"""
        CREATE OR REPLACE TEMP VIEW cerveau AS
        SELECT v.*, p.site FROM voxels v JOIN patients p ON v.patient_id = p.patient_id
        WHERE v.frac_cerveau >= {config.SEUIL_CERVEAU} AND v.intensite > 0
    """)


# --- Requêtes ----------------------------------------------------------------
def desequilibre(spark) -> tuple[pd.DataFrame, pd.DataFrame]:
    glob = spark.sql("SELECT label, COUNT(*) AS n_blocs FROM voxels GROUP BY label ORDER BY label").toPandas()
    par_patient = spark.sql("""
        SELECT v.patient_id, p.site,
               COUNT(*)                     AS n_blocs,
               SUM(v.label)                 AS n_blocs_lesion,
               ROUND(100 * AVG(v.label), 3) AS pct_lesion,
               p.vol_lesion_ml
        FROM voxels v JOIN patients p ON v.patient_id = p.patient_id
        GROUP BY v.patient_id, p.site, p.vol_lesion_ml
        ORDER BY pct_lesion
    """).toPandas()
    return glob, par_patient


def classes_taille(spark) -> pd.DataFrame:
    """Répartition des lésions par classe de volume."""
    return spark.sql("""
        SELECT CASE WHEN vol_lesion_ml < 1   THEN '1. < 1 mL'
                    WHEN vol_lesion_ml < 10  THEN '2. 1-10 mL'
                    WHEN vol_lesion_ml < 50  THEN '3. 10-50 mL'
                    ELSE                          '4. >= 50 mL' END AS classe,
               COUNT(*) AS n_patients,
               ROUND(MIN(vol_lesion_ml), 2) AS min_ml,
               ROUND(MAX(vol_lesion_ml), 2) AS max_ml
        FROM patients GROUP BY 1 ORDER BY 1
    """).toPandas()


def intensite_par_patient(spark) -> pd.DataFrame:
    """Quantiles approchés de l'intensité brute par patient (blocs de cerveau)."""
    df = spark.sql("""
        SELECT patient_id, site,
               percentile_approx(intensite, array(0.05, 0.25, 0.5, 0.75, 0.95), 2000) AS q,
               AVG(intensite) AS moyenne, STDDEV(intensite) AS ecart_type, COUNT(*) AS n_blocs
        FROM cerveau GROUP BY patient_id, site
    """).toPandas()
    q = pd.DataFrame(df.pop("q").tolist(), columns=["p05", "p25", "mediane", "p75", "p95"])
    return pd.concat([df, q], axis=1).sort_values(["site", "mediane"]).reset_index(drop=True)


def cerveau_zscore(spark):
    """Aperçu de l'étape 5 : z-score par patient (statistiques jointes en broadcast)."""
    cerveau = spark.table("cerveau")
    stats = cerveau.groupBy("patient_id").agg(F.avg("intensite").alias("mu"), F.stddev("intensite").alias("sigma"))
    return (cerveau.join(F.broadcast(stats), "patient_id")
            .withColumn("z", (F.col("intensite") - F.col("mu")) / F.col("sigma")))


def zscore_par_patient(spark) -> pd.DataFrame:
    df = (cerveau_zscore(spark).groupBy("patient_id", "site")
          .agg(F.percentile_approx("z", [0.05, 0.25, 0.5, 0.75, 0.95], 2000).alias("q")).toPandas())
    q = pd.DataFrame(df.pop("q").tolist(), columns=["p05", "p25", "mediane", "p75", "p95"])
    return pd.concat([df, q], axis=1)


def resume_centres(spark) -> pd.DataFrame:
    """Par centre : médiane et quantiles de l'intensité brute."""
    df = spark.sql("""
        SELECT site, COUNT(DISTINCT patient_id) AS n_patients, COUNT(*) AS n_blocs,
               percentile_approx(intensite, array(0.05, 0.5, 0.95), 2000) AS q,
               ROUND(AVG(intensite), 1) AS moyenne
        FROM cerveau GROUP BY site
    """).toPandas()
    q = pd.DataFrame(df.pop("q").tolist(), columns=["p05", "mediane", "p95"])
    return pd.concat([df, q], axis=1).sort_values("mediane").reset_index(drop=True)


def centres_principaux(spark, n: int = CENTRES_HISTO) -> list[str]:
    lignes = spark.sql(f"""
        SELECT site FROM patients GROUP BY site
        ORDER BY COUNT(*) DESC, site LIMIT {n}
    """).collect()   # n lignes
    return [r.site for r in lignes]


def histogramme(df, valeur: str, largeur: float, groupe: str) -> pd.DataFrame:
    """Histogramme calculé dans Spark (comptes par classe), normalisé en densité côté driver."""
    h = (df.withColumn("bin", F.floor(F.col(valeur) / largeur))
           .groupBy(groupe, "bin").count().toPandas())
    h["centre_bin"] = (h["bin"] + 0.5) * largeur
    h["densite"] = h["count"] / h.groupby(groupe)["count"].transform("sum") / largeur
    return h.sort_values([groupe, "bin"])


def rapport_inter_intra(stats: pd.DataFrame) -> float:
    """Dispersion des médianes entre patients / dispersion moyenne au sein d'un patient (IQR).

    Sans unité : comparable entre intensités brutes et z-scores.
    """
    return float(stats["mediane"].std() / (stats["p75"] - stats["p25"]).mean())


# --- Figures -----------------------------------------------------------------
def fig_desequilibre(par_patient: pd.DataFrame, glob: pd.DataFrame, chemin) -> None:
    pct_global = 100 * glob.loc[glob.label == 1, "n_blocs"].sum() / glob["n_blocs"].sum()
    d = par_patient.sort_values("pct_lesion")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(range(len(d)), d["pct_lesion"], color=BLEU, width=0.7)
    ax.axhline(pct_global, color=TEXTE_2, linewidth=1, linestyle="--")
    ax.text(0.3, pct_global, f" global : {pct_global:.2f} %", va="bottom", color=TEXTE, fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d["site"], rotation=90, fontsize=7)
    ax.set_ylabel("Blocs étiquetés lésion (%)", color=TEXTE)
    ax.set_xlabel("Patients triés par proportion de lésion (centre indiqué)", color=TEXTE)
    ax.set_title("Déséquilibre des classes : part des blocs de lésion par patient", color=TEXTE, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def fig_taille_lesions(par_patient: pd.DataFrame, chemin) -> None:
    v = par_patient["vol_lesion_ml"]
    bins = np.logspace(np.log10(max(v.min(), 0.01)), np.log10(v.max()), 13)
    fig, ax = plt.subplots(figsize=(7, 4))
    comptes, _, _ = ax.hist(v, bins=bins, color=BLEU, edgecolor="white", linewidth=2)
    haut = comptes.max() + 1.5   # place au-dessus des barres pour l'annotation
    ax.set_ylim(0, haut)
    ax.axvline(v.median(), color=TEXTE_2, linestyle="--", linewidth=1)
    ax.text(v.median(), haut - 0.2, f"médiane {v.median():.1f} mL ", color=TEXTE, fontsize=9, va="top", ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("Volume de lésion (mL, échelle log)", color=TEXTE)
    ax.set_ylabel("Nombre de patients", color=TEXTE)
    ax.set_title("Taille des lésions (40 patients)", color=TEXTE, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def _panneau_quantiles(ax, stats: pd.DataFrame, ordre: list[str]) -> None:
    """Un patient = un point (médiane), un trait épais (P25-P75) et un trait fin (P5-P95)."""
    d = stats.set_index("patient_id").loc[ordre].reset_index()
    x = np.arange(len(d))
    ax.vlines(x, d["p05"], d["p95"], color=BLEU, linewidth=1, alpha=0.6)
    ax.vlines(x, d["p25"], d["p75"], color=BLEU, linewidth=4)
    ax.scatter(x, d["mediane"], s=22, color="white", edgecolor=BLEU, linewidth=1.5, zorder=3)
    # séparateurs et noms de centres
    sites = d["site"].tolist()
    debut = 0
    for i in range(1, len(sites) + 1):
        if i == len(sites) or sites[i] != sites[debut]:
            if i < len(sites):
                ax.axvline(i - 0.5, color=GRILLE, linewidth=0.8)
            debut = i
    centres = d.groupby("site", sort=False).apply(lambda g: g.index.to_numpy().mean(), include_groups=False)
    ax.set_xticks(centres.values)
    ax.set_xticklabels(centres.index, rotation=90, fontsize=7)
    ax.set_xlim(-0.7, len(d) - 0.3)
    style_axes(ax)


def fig_intensite_patients(brut: pd.DataFrame, z: pd.DataFrame, chemin) -> None:
    ordre = brut.sort_values(["site", "mediane"])["patient_id"].tolist()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    _panneau_quantiles(ax1, brut, ordre)
    ax1.set_yscale("log")
    ax1.set_ylabel("Intensité brute (log)", color=TEXTE)
    ax1.set_title("Intensité par patient, regroupée par centre : brute (haut) et après z-score par patient (bas)",
                  color=TEXTE, loc="left")
    _panneau_quantiles(ax2, z, ordre)
    ax2.axhline(0, color=TEXTE_2, linewidth=0.8)
    ax2.set_ylabel("z-score", color=TEXTE)
    ax2.set_xlabel("Centre (point : médiane, trait épais : P25-P75, trait fin : P5-P95)", color=TEXTE)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def fig_histo_centres(h_brut: pd.DataFrame, h_z: pd.DataFrame, centres: list[str], chemin) -> None:
    couleurs = dict(zip(centres, [BLEU, ORANGE, AQUA]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    for c in centres:
        b = h_brut[h_brut.site == c]
        ax1.plot(10 ** b["centre_bin"], b["densite"], color=couleurs[c], linewidth=2, label=c)
        zc = h_z[h_z.site == c]
        ax2.plot(zc["centre_bin"], zc["densite"], color=couleurs[c], linewidth=2, label=c)
    ax1.set_xscale("log")
    ax1.set_xlabel("Intensité brute (échelle log)", color=TEXTE)
    ax1.set_title("Avant normalisation", color=TEXTE, loc="left")
    ax2.set_xlabel("z-score par patient", color=TEXTE)
    ax2.set_xlim(-Z_MAX, Z_MAX)
    ax2.set_title("Après z-score par patient", color=TEXTE, loc="left")
    ax1.set_ylabel("Densité", color=TEXTE)
    for ax in (ax1, ax2):
        style_axes(ax)
        ax.legend(frameon=False, title="Centre", labelcolor=TEXTE)
    fig.suptitle(f"Distribution des intensités des blocs de cerveau, {len(centres)} centres les plus représentés",
                 color=TEXTE, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def fig_lesion_vs_sain(h: pd.DataFrame, chemin) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, nom, couleur in [(0, "sain", BLEU), (1, "lésion", ORANGE)]:
        d = h[h.label == label]
        ax.plot(d["centre_bin"], d["densite"], color=couleur, linewidth=2, label=nom)
    ax.set_xlim(-Z_MAX, Z_MAX)
    ax.set_xlabel("z-score par patient", color=TEXTE)
    ax.set_ylabel("Densité", color=TEXTE)
    ax.set_title("Intensité normalisée : blocs sains et blocs de lésion", color=TEXTE, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXTE)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# --- Programme principal -----------------------------------------------------
def main() -> None:
    debut = time.perf_counter()
    spark = config.get_spark()
    enregistrer_vues(spark)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. déséquilibre des classes
    glob, par_patient = desequilibre(spark)
    n_total = int(glob["n_blocs"].sum())
    n_lesion = int(glob.loc[glob.label == 1, "n_blocs"].sum())
    log.info("Blocs : %d dont %d lésion (%.2f %%), ratio sain/lésion = %.0f pour 1",
             n_total, n_lesion, 100 * n_lesion / n_total, (n_total - n_lesion) / n_lesion)
    log.info("Part de lésion par patient : min %.3f %%, médiane %.2f %%, max %.2f %%",
             par_patient.pct_lesion.min(), par_patient.pct_lesion.median(), par_patient.pct_lesion.max())

    # 2. taille des lésions
    tailles = classes_taille(spark)
    log.info("Lésions par classe de volume :\n%s", tailles.to_string(index=False))

    # 3. intensités : par patient, par centre, avant et après z-score
    brut = intensite_par_patient(spark)
    z = zscore_par_patient(spark)
    centres = resume_centres(spark)
    log.info("Intensité brute par centre (blocs de cerveau) :\n%s", centres.to_string(index=False))
    ratio_medianes = brut["mediane"].max() / brut["mediane"].min()
    inter_intra_brut, inter_intra_z = rapport_inter_intra(brut), rapport_inter_intra(z)
    log.info("Médiane d'intensité par patient : de %.1f à %.1f (facteur %.0f)",
             brut["mediane"].min(), brut["mediane"].max(), ratio_medianes)
    log.info("Dispersion entre patients / dispersion intra-patient : %.2f brut, %.2f après z-score",
             inter_intra_brut, inter_intra_z)

    principaux = centres_principaux(spark)
    cerveau = spark.table("cerveau").filter(F.col("site").isin(principaux))
    h_brut = histogramme(cerveau.withColumn("log_i", F.log10("intensite")), "log_i", LARGEUR_BIN_LOG, "site")
    zdf = cerveau_zscore(spark).filter(F.abs("z") <= Z_MAX)
    h_z = histogramme(zdf.filter(F.col("site").isin(principaux)), "z", LARGEUR_BIN_Z, "site")
    h_label = histogramme(zdf, "z", LARGEUR_BIN_Z, "label")
    moy_z = (cerveau_zscore(spark).groupBy("label").agg(F.round(F.avg("z"), 3).alias("z_moyen"))
             .orderBy("label").toPandas())
    log.info("z-score moyen par classe :\n%s", moy_z.to_string(index=False))

    # 4. figures et tableaux
    figs = config.FIGURES_DIR
    fig_desequilibre(par_patient, glob, figs / "01_desequilibre_classes.png")
    fig_taille_lesions(par_patient, figs / "02_taille_lesions.png")
    fig_intensite_patients(brut, z, figs / "03_intensite_par_patient.png")
    fig_histo_centres(h_brut, h_z, principaux, figs / "04_histogrammes_centres.png")
    fig_lesion_vs_sain(h_label, figs / "05_intensite_lesion_vs_sain.png")

    par_patient.merge(brut[["patient_id", "p05", "p25", "mediane", "p75", "p95"]], on="patient_id") \
        .to_csv(config.REPORTS_DIR / "exploration_patients.csv", index=False)
    centres.to_csv(config.REPORTS_DIR / "exploration_centres.csv", index=False)
    resume = {
        "n_blocs": n_total, "n_blocs_lesion": n_lesion,
        "pct_lesion": round(100 * n_lesion / n_total, 3),
        "ratio_sain_lesion": round((n_total - n_lesion) / n_lesion, 1),
        "vol_lesion_ml_median": round(float(par_patient.vol_lesion_ml.median()), 2),
        "classes_taille": tailles.to_dict(orient="records"),
        "mediane_intensite_min": round(float(brut["mediane"].min()), 1),
        "mediane_intensite_max": round(float(brut["mediane"].max()), 1),
        "facteur_medianes": round(float(ratio_medianes), 1),
        "inter_intra_brut": round(inter_intra_brut, 3),
        "inter_intra_zscore": round(inter_intra_z, 3),
        "z_moyen_par_label": moy_z.to_dict(orient="records"),
        "centres_histogrammes": principaux,
    }
    (config.REPORTS_DIR / "exploration_resume.json").write_text(
        json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("5 figures dans %s, tableaux dans %s (%.1f s)", figs, config.REPORTS_DIR, time.perf_counter() - debut)
    config.stop_spark()


if __name__ == "__main__":
    config.lancer(main)
