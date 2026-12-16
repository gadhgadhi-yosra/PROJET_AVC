"""Étape 10 : optimisation, mesures avant / après.

Trois expériences sur un sous-ensemble de patients (10 par défaut), 3 répétitions, médiane :

1. cache / persist : trois actions sur le même DataFrame de features (normalisation + voisinage) ;
   sans cache, chaque action recalcule les fenêtres ;
2. spark.sql.shuffle.partitions : 200 (défaut Spark), 16 (notre réglage) et 4, AQE désactivé
   pour voir l'effet brut du réglage, puis 200 avec AQE ;
3. écriture partitionBy(patient_id) : sans repartition, chaque tâche écrit un fichier par
   patient rencontré ; avec repartition("patient_id"), un fichier par patient.

La partie mémoire (spark.driver.memory, PARALLELISME_NIFTI) vient des incidents mesurés
pendant l'ingestion et le calcul des features : voir reports/notes_rapport.md.

Usage : python -m src.optimisation [--limite 10] [--repetitions 3]
"""
from __future__ import annotations

import argparse
import shutil
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src import config
from src.avance import memes_resultats, mesurer
from src.exploration import BLEU, ORANGE, TEXTE, TEXTE_2, style_axes
from src.features import normaliser, voisinage_fenetres
from src.outils import vers_markdown

log = config.get_logger("optimisation")

BENCH_DIR = config.DATA_DIR / "bench_ecriture"
REPRISE_DIR = config.DATA_DIR / "reprise_optimisation"


def actions_repetees(df: DataFrame) -> list:
    """Trois actions typiques d'une exploration : comptes, moyennes par classe, histogramme.

    Les trois utilisent des features de fenêtre : si une action ne lit que label ou int_norm,
    Catalyst supprime les fenêtres inutiles (élagage des colonnes) et le cache n'a rien à épargner.
    """
    r1 = df.filter(F.col("contraste6") > 0).groupBy("label").count().collect()
    r2 = df.groupBy("label").agg(F.avg("moy6"), F.avg("contraste6"), F.avg("std6")).collect()
    r3 = df.groupBy(F.floor(F.col("moy6") * 2).alias("b")).count().collect()
    return [sorted(tuple(r) for r in x) for x in (r1, r2, r3)]


def taille_cache(spark) -> tuple[float, float]:
    """Mémoire et disque occupés par les données en cache (Mo), d'après le BlockManager."""
    infos = spark.sparkContext._jsc.sc().getRDDStorageInfo()
    memoire = sum(i.memSize() for i in infos) / 1e6
    disque = sum(i.diskSize() for i in infos) / 1e6
    return memoire, disque


def exp_cache(spark, base, repetitions: int) -> list[dict]:
    variantes = {"sans cache": None, "persist MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
                 "persist DISK_ONLY": StorageLevel.DISK_ONLY}
    mesures = {nom: [] for nom in variantes}
    resultats, tailles = {}, {}
    for rep in range(repetitions):
        for nom, niveau in variantes.items():
            df = voisinage_fenetres(normaliser(base()), rayon2=True)
            debut = time.perf_counter()
            if niveau is not None:
                df = df.persist(niveau)
            res = actions_repetees(df)
            mesures[nom].append(time.perf_counter() - debut)
            if rep == 0:
                resultats[nom] = res
                tailles[nom] = taille_cache(spark) if niveau is not None else (0.0, 0.0)
            df.unpersist(blocking=True)
            spark.sparkContext._jvm.System.gc()
    assert all(all(memes_resultats(a, b) for a, b in zip(r, resultats["sans cache"])) for r in resultats.values()), \
        "résultats différents selon le cache"
    return [{"experience": "cache", "variante": nom, "duree_mediane_s": round(statistics.median(d), 2),
             "durees_s": " / ".join(f"{x:.1f}" for x in d), "cache_memoire_mo": round(tailles[nom][0], 1),
             "cache_disque_mo": round(tailles[nom][1], 1), "retenu": nom == "persist MEMORY_AND_DISK"}
            for nom, d in mesures.items()]


def exp_partitions(spark, base, repetitions: int) -> list[dict]:
    def requete():
        return (voisinage_fenetres(normaliser(base()), rayon2=False)
                .groupBy("patient_id", "label").agg(F.count("*").alias("n"), F.avg("contraste6").alias("c")))
    reglages = {"200, AQE désactivé": {"spark.sql.shuffle.partitions": "200", "spark.sql.adaptive.enabled": "false"},
                "16, AQE désactivé": {"spark.sql.shuffle.partitions": "16", "spark.sql.adaptive.enabled": "false"},
                "4, AQE désactivé": {"spark.sql.shuffle.partitions": "4", "spark.sql.adaptive.enabled": "false"},
                "200, AQE activé": {"spark.sql.shuffle.partitions": "200", "spark.sql.adaptive.enabled": "true"},
                "16, AQE activé (config du projet)": {"spark.sql.shuffle.partitions": "16",
                                                      "spark.sql.adaptive.enabled": "true"}}
    res = mesurer(spark, {nom: requete for nom in reglages}, repetitions, reglages)
    ref = res["16, AQE activé (config du projet)"]["resultat"]
    assert all(memes_resultats(r["resultat"], ref) for r in res.values()), "résultats différents selon les partitions"
    return [{"experience": "partitions de shuffle", "variante": nom,
             "duree_mediane_s": round(statistics.median(r["durees"]), 2),
             "durees_s": " / ".join(f"{x:.1f}" for x in r["durees"]), "taches": r["taches"][0],
             "retenu": nom.endswith("(config du projet)")} for nom, r in res.items()]


def compter_fichiers(dossier) -> tuple[int, float]:
    fichiers = list(dossier.rglob("*.parquet"))
    return len(fichiers), sum(f.stat().st_size for f in fichiers) / 1e6


def exp_ecriture(spark, base, repetitions: int) -> list[dict]:
    variantes = {"sans repartition": lambda df: df,
                 "repartition(patient_id)": lambda df: df.repartition("patient_id")}
    mesures = {nom: [] for nom in variantes}
    fichiers = {}
    for rep in range(repetitions):
        for i, (nom, preparer) in enumerate(variantes.items()):
            sortie = BENCH_DIR / f"v{i}"
            df = preparer(base().repartition(8))   # 8 partitions mélangées, comme après un calcul
            debut = time.perf_counter()
            df.write.mode("overwrite").partitionBy("patient_id").parquet(str(sortie))
            mesures[nom].append(time.perf_counter() - debut)
            fichiers[nom] = compter_fichiers(sortie)
    shutil.rmtree(BENCH_DIR, ignore_errors=True)
    return [{"experience": "écriture partitionnée", "variante": nom,
             "duree_mediane_s": round(statistics.median(d), 2), "durees_s": " / ".join(f"{x:.1f}" for x in d),
             "fichiers": fichiers[nom][0], "taille_mo": round(fichiers[nom][1], 1),
             "retenu": nom == "repartition(patient_id)"} for nom, d in mesures.items()]


def fig_benchmark(tableau: pd.DataFrame, chemin) -> None:
    experiences = list(dict.fromkeys(tableau.experience))
    fig, axes = plt.subplots(len(experiences), 1, figsize=(9, 2.2 + 1.2 * len(tableau)), squeeze=False,
                             gridspec_kw={"height_ratios": [tableau.experience.eq(e).sum() for e in experiences]})
    for ax, exp in zip(axes[:, 0], experiences):
        t = tableau[tableau.experience == exp].iloc[::-1]
        couleurs = [ORANGE if r else BLEU for r in t.retenu]
        ax.barh(t.variante, t.duree_mediane_s, color=couleurs, height=0.6)
        for y, v in enumerate(t.duree_mediane_s):
            ax.text(v, y, f" {v:.1f} s", va="center", fontsize=8, color=TEXTE)
        ax.set_title(exp.capitalize(), color=TEXTE, loc="left", fontsize=10)
        ax.set_xlim(0, t.duree_mediane_s.max() * 1.18)
        style_axes(ax)
        ax.tick_params(axis="y", labelsize=8)
    axes[-1, 0].set_xlabel("Durée médiane sur 3 répétitions (s)", color=TEXTE)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLEU)],
               labels=["réglage retenu", "autre réglage"], loc="upper right", frameon=False, fontsize=8,
               labelcolor=TEXTE_2)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def ecrire_markdown(tableau: pd.DataFrame, n_patients: int, n_blocs: int) -> None:
    colonnes = [c for c in tableau.columns if c != "experience"]
    texte = [f"# Optimisation : mesures avant / après\n\n{n_patients} patients, {n_blocs} blocs, "
             "3 répétitions (médiane), mode local[*].\n"]
    for exp, t in tableau.groupby("experience", sort=False):
        t = t[colonnes].dropna(axis=1, how="all")
        texte += [f"\n## {exp.capitalize()}\n\n", vers_markdown(t, decimales=2), "\n"]
    (config.REPORTS_DIR / "benchmark.md").write_text("".join(texte), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limite", type=int, default=10, help="nombre de patients utilisés")
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()

    spark = config.get_spark()
    ids = sorted(r.patient_id for r in spark.read.parquet(str(config.PATIENTS_DIR)).select("patient_id").collect())
    choisis = ids[:args.limite]

    def base():
        return spark.read.parquet(str(config.VOXELS_DIR)).filter(F.col("patient_id").isin(choisis))

    n_blocs = base().count()
    log.info("Optimisation sur %d patients (%d blocs), %d répétitions", len(choisis), n_blocs, args.repetitions)
    # point de reprise par expérience : si la surveillance arrête le script, on ne refait pas les expériences finies
    # (les variantes d'une même expérience sont toujours mesurées dans la même session, donc comparables)
    signature = f"{len(choisis)}-{n_blocs}-{args.repetitions}"
    lignes = []
    for nom, exp in (("cache", exp_cache), ("partitions", exp_partitions), ("ecriture", exp_ecriture)):
        sauve = REPRISE_DIR / f"{nom}_{signature}.csv"
        if sauve.exists():
            lignes += pd.read_csv(sauve).to_dict("records")
            log.info("Expérience %s déjà faite, reprise depuis %s", nom, sauve.name)
            continue
        debut = time.perf_counter()
        res = exp(spark, base, args.repetitions)
        REPRISE_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res).to_csv(sauve, index=False)
        lignes += res
        log.info("Expérience %s terminée en %.0f s", nom, time.perf_counter() - debut)
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(config.REPORTS_DIR / "benchmark.csv", index=False)
    ecrire_markdown(tableau, len(choisis), n_blocs)
    fig_benchmark(tableau, config.FIGURES_DIR / "09_benchmark_optimisation.png")
    log.info("Mesures :\n%s", tableau[["experience", "variante", "duree_mediane_s"]].to_string(index=False))
    shutil.rmtree(REPRISE_DIR, ignore_errors=True)


if __name__ == "__main__":
    config.lancer(main)
