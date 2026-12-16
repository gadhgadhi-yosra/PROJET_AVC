"""Étape 7 : techniques Spark avancées, mesurées et documentées.

Chaque expérience compare deux (ou trois) variantes d'une même requête : même résultat,
plan physique (explain) et temps médian sur plusieurs mesures exécutées à tour de rôle.

1. Broadcast join contre sort-merge join (jointure voxels x infos patients)
2. Adaptive Query Execution activée ou non (nombre de tâches, fusion des partitions)
3. Élagage des partitions Parquet (filtre sur patient_id, colonne de partitionnement)
4. Pandas UDF contre UDF Python ligne à ligne contre fonction native
5. Fonctions de fenêtre : rappel des mesures de l'étape 5 (plans enregistrés)

Résultats : reports/spark_avance.csv, reports/spark_avance.md, plans dans reports/plans/.

Usage : python -m src.avance [--limite N]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf
from pyspark.sql.types import DoubleType

from src import config
from src.features import compter_operateurs, plan_physique
from src.outils import vers_markdown

log = config.get_logger("avance")
PLANS_DIR = config.REPORTS_DIR / "plans"


def mesurer(spark, variantes: dict, repetitions: int = 3, reglages: dict | None = None) -> dict:
    """Exécute chaque variante à tour de rôle ; renvoie durées, résultat et plan final (après exécution).

    variantes : nom -> fonction sans argument qui renvoie un DataFrame (petit résultat)
    reglages  : nom -> {clé de configuration: valeur} appliqués pendant la variante
    """
    reglages = reglages or {}
    res = {nom: {"durees": [], "taches": []} for nom in variantes}
    for rep in range(repetitions):
        for nom, fabrique in variantes.items():
            anciens = {k: spark.conf.get(k) for k in reglages.get(nom, {})}
            for k, v in reglages.get(nom, {}).items():
                spark.conf.set(k, v)
            groupe = f"mesure-{nom}-{rep}"
            spark.sparkContext.setJobGroup(groupe, nom)
            df = fabrique()
            debut = time.perf_counter()
            lignes = df.collect()   # résultats agrégés : quelques lignes
            res[nom]["durees"].append(time.perf_counter() - debut)
            res[nom]["taches"].append(nombre_taches(spark, groupe))
            if rep == 0:
                res[nom]["resultat"] = sorted(tuple(v for v in r)
                                              for r in lignes)
                res[nom]["plan"] = plan_physique(df)   # plan final (AQE) après exécution
            for k, v in anciens.items():
                if v is None:
                    spark.conf.unset(k)   # réglage absent au départ : on revient à la valeur par défaut
                else:
                    spark.conf.set(k, v)
            spark.sparkContext._jvm.System.gc()
    spark.sparkContext.setJobGroup("", "")
    return res


def nombre_taches(spark, groupe: str) -> int:
    """Nombre total de tâches lancées par les jobs d'un groupe (via le statusTracker)."""
    suivi = spark.sparkContext.statusTracker()
    total = 0
    for job_id in suivi.getJobIdsForGroup(groupe):
        job = suivi.getJobInfo(job_id)
        for stage_id in (job.stageIds if job else []):
            stage = suivi.getStageInfo(stage_id)
            total += stage.numTasks if stage else 0
    return total


def memes_resultats(a: list, b: list, tol: float = 1e-9) -> bool:
    """Égalité des lignes de résultat, à une tolérance relative près pour les flottants
    (l'ordre de sommation change avec le plan, donc les derniers chiffres aussi)."""
    if len(a) != len(b):
        return False
    for la, lb in zip(a, b):
        if len(la) != len(lb):
            return False
        for va, vb in zip(la, lb):
            if isinstance(va, float) and isinstance(vb, float):
                if abs(va - vb) > tol * max(1.0, abs(va), abs(vb)):
                    return False
            elif va != vb:
                return False
    return True


def bilan(experience: str, res: dict, commentaire: dict | None = None) -> list[dict]:
    lignes = []
    reference = None
    for nom, r in res.items():
        fichier = PLANS_DIR / f"avance_{experience}_{nom}.txt".replace(" ", "_")
        fichier.write_text(r["plan"], encoding="utf-8")
        if reference is None:
            reference = r["resultat"]
        lignes.append({"experience": experience, "variante": nom,
                       "duree_mediane_s": round(float(np.median(r["durees"])), 2),
                       "durees_s": " / ".join(f"{d:.2f}" for d in r["durees"]),
                       "taches": int(np.median(r["taches"])),
                       "meme_resultat": memes_resultats(r["resultat"], reference),
                       **compter_operateurs(r["plan"]), "plan": fichier.name,
                       "commentaire": (commentaire or {}).get(nom, "")})
    return lignes


# --- Expériences -------------------------------------------------------------
def exp_jointure(spark, voxels, patients) -> list[dict]:
    """La table patients (40 lignes) est diffusée à chaque tâche : pas de shuffle de la grande table."""
    def requete(diffuser: bool):
        p = F.broadcast(patients) if diffuser else patients
        return voxels.join(p, "patient_id").groupBy("site").agg(F.count("*").alias("n"),
                                                                 F.avg("intensite").alias("moyenne"))
    sans_broadcast = {"spark.sql.autoBroadcastJoinThreshold": "-1",
                      "spark.sql.adaptive.autoBroadcastJoinThreshold": "-1"}
    res = mesurer(spark, {"broadcast": lambda: requete(True), "sort_merge": lambda: requete(False)},
                  reglages={"sort_merge": sans_broadcast})
    return bilan("jointure", res, {"broadcast": "indice F.broadcast",
                                   "sort_merge": "diffusion désactivée (seuils à -1)"})


def exp_aqe(spark, voxels) -> list[dict]:
    """Agrégation avec 200 partitions de shuffle : AQE fusionne les petites partitions."""
    def requete():
        return (voxels.groupBy("patient_id", "z").agg(F.avg("intensite").alias("m"))
                .groupBy("patient_id").agg(F.round(F.avg("m"), 3).alias("moyenne_coupes")))
    base = {"spark.sql.shuffle.partitions": "200"}
    res = mesurer(spark, {"aqe_active": requete, "aqe_inactive": requete},
                  reglages={"aqe_active": {**base, "spark.sql.adaptive.enabled": "true"},
                            "aqe_inactive": {**base, "spark.sql.adaptive.enabled": "false"}})
    return bilan("aqe", res, {"aqe_active": "200 partitions de shuffle, fusion à l'exécution",
                              "aqe_inactive": "200 partitions de shuffle, toutes exécutées"})


def exp_elagage(spark, voxels, patient_id: str) -> list[dict]:
    """Filtre sur la colonne de partitionnement : un seul dossier lu au lieu de tous."""
    n = voxels.filter(F.col("patient_id") == patient_id).count()
    # même sélection, mais le prédicat mélange colonne de partition et colonne de données
    # (x < 0 n'arrive jamais) : il ne peut pas servir à l'élagage, tous les fichiers sont ouverts
    res = mesurer(spark, {
        "filtre_partition": lambda: voxels.filter(F.col("patient_id") == patient_id).agg(F.count("*").alias("n")),
        "filtre_mixte": lambda: voxels.filter((F.col("patient_id") == patient_id) | (F.col("x") < 0))
                                      .agg(F.count("*").alias("n")),
    })
    log.info("Élagage : %d blocs pour %s", n, patient_id)
    return bilan("elagage", res, {"filtre_partition": "PartitionFilters dans le plan",
                                  "filtre_mixte": "patient_id = p OR x < 0 : pas d'élagage"})


@pandas_udf(DoubleType())   # type objet : pas besoin de session active à l'import
def _log1p_pandas(v: pd.Series) -> pd.Series:
    return np.log1p(v.clip(lower=0))


@udf(DoubleType())
def _log1p_python(v):
    return float(np.log1p(max(v, 0.0))) if v is not None else None


def exp_udf(spark, voxels) -> list[dict]:
    """Même calcul (log1p de l'intensité) : fonction native, Pandas UDF (Arrow, par lots), UDF Python."""
    def requete(colonne):
        # somme entière (millièmes) : exacte et indépendante de l'ordre de sommation, donc comparable
        return voxels.select(colonne.alias("v")).agg(F.sum(F.floor(F.col("v") * 1000)).alias("somme_milliemes"),
                                                    F.count("v").alias("n"))
    res = mesurer(spark, {
        "native": lambda: requete(F.log1p(F.greatest(F.col("intensite"), F.lit(0.0)))),
        "pandas_udf": lambda: requete(_log1p_pandas(F.col("intensite").cast("double"))),
        "udf_python": lambda: requete(_log1p_python(F.col("intensite").cast("double"))),
    })
    return bilan("udf", res, {"native": "expression Catalyst, sans Python",
                              "pandas_udf": "lots Arrow, calcul vectorisé numpy",
                              "udf_python": "une ligne à la fois, sérialisation pickle"})


def rappel_fenetres() -> list[dict]:
    """Opérateurs du plan des features (étape 5) et mesures de la comparaison du voisinage."""
    lignes = []
    plan = PLANS_DIR / "features_complet.txt"
    if plan.exists():
        ops = compter_operateurs(plan.read_text(encoding="utf-8"))
        lignes.append({"experience": "fenetres", "variante": "plan des features complètes, sans cache", **ops,
                       "plan": plan.name, "commentaire": "3 fenêtres (une par axe) dans chaque branche de la symétrie"})
    plan = PLANS_DIR / "features_complet_cache.txt"
    if plan.exists():
        ops = compter_operateurs(plan.read_text(encoding="utf-8"))
        lignes.append({"experience": "fenetres", "variante": "plan des features complètes, voisinage en cache", **ops,
                       "plan": plan.name, "commentaire": "3 fenêtres calculées une fois, dans le sous-plan en cache"})
    comp = config.REPORTS_DIR / "comparaison_voisinage.csv"
    if comp.exists():
        for r in pd.read_csv(comp).itertuples():
            lignes.append({"experience": "fenetres", "variante": r.methode, "duree_mediane_s": r.duree_mediane_s,
                           "durees_s": r.durees_s, "exchange": r.exchange, "sort": r.sort, "window": r.window,
                           "sort_merge_join": r.sort_merge_join, "plan": r.plan,
                           "commentaire": f"comparaison du voisinage, {r.n_patients} patients"})
    return lignes


# --- Rapport -----------------------------------------------------------------
def ecrire_markdown(tableau: pd.DataFrame, chemin, n_blocs: int, n_patients: int) -> None:
    colonnes = ["variante", "duree_mediane_s", "taches", "exchange", "sort", "broadcast_join", "sort_merge_join",
                "meme_resultat", "commentaire"]
    morceaux = [f"# Techniques Spark avancées : mesures\n\nTable de voxels : {n_blocs} blocs, {n_patients} patients. "
                "Durées : médiane de 3 mesures exécutées à tour de rôle. Plans complets dans `reports/plans/`.\n"]
    titres = {"jointure": "Broadcast join contre sort-merge join", "aqe": "Adaptive Query Execution",
              "elagage": "Élagage des partitions Parquet", "udf": "Pandas UDF, UDF Python et fonction native",
              "fenetres": "Fonctions de fenêtre (rappel de l'étape 5)"}
    for exp, titre in titres.items():
        d = tableau[tableau.experience == exp]
        if d.empty:
            continue
        cols = [c for c in colonnes if c in d.columns and d[c].notna().any()]
        morceaux.append(f"\n## {titre}\n\n" + vers_markdown(d[cols]) + "\n")
    chemin.write_text("".join(morceaux), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Techniques Spark avancées : mesures et plans")
    parser.add_argument("--limite", type=int, default=None, help="ne garder que les N premiers patients")
    args = parser.parse_args()
    PLANS_DIR.mkdir(parents=True, exist_ok=True)

    spark = config.get_spark()
    voxels = spark.read.parquet(str(config.VOXELS_DIR))
    patients = spark.read.parquet(str(config.PATIENTS_DIR)).select("patient_id", "site")
    ids = [r.patient_id for r in patients.select("patient_id").orderBy("patient_id").collect()]   # 40 lignes
    if args.limite:
        ids = ids[:args.limite]
        voxels = voxels.filter(F.col("patient_id").isin(ids))
        patients = patients.filter(F.col("patient_id").isin(ids))
    n_blocs = voxels.count()
    log.info("Données : %d blocs, %d patients", n_blocs, len(ids))

    lignes = []
    for nom, exp in [("jointure", lambda: exp_jointure(spark, voxels, patients)),
                     ("aqe", lambda: exp_aqe(spark, voxels)),
                     ("elagage", lambda: exp_elagage(spark, spark.read.parquet(str(config.VOXELS_DIR)), ids[0])),
                     ("udf", lambda: exp_udf(spark, voxels))]:
        debut = time.perf_counter()
        resultat = exp()
        lignes += resultat
        log.info("Expérience %s (%.0f s) :\n%s", nom, time.perf_counter() - debut,
                 pd.DataFrame(resultat)[["variante", "duree_mediane_s", "taches", "exchange", "meme_resultat"]]
                 .to_string(index=False))
        if not all(r["meme_resultat"] for r in resultat):
            raise AssertionError(f"Les variantes de l'expérience {nom} ne donnent pas le même résultat")
    lignes += rappel_fenetres()

    tableau = pd.DataFrame(lignes)
    tableau.to_csv(config.REPORTS_DIR / "spark_avance.csv", index=False)
    ecrire_markdown(tableau, config.REPORTS_DIR / "spark_avance.md", n_blocs, len(ids))
    log.info("Mesures écrites dans %s", config.REPORTS_DIR / "spark_avance.md")
    config.stop_spark()


if __name__ == "__main__":
    config.lancer(main)
