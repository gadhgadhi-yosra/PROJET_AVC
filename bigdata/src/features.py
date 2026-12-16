"""Étape 5 : features, découpage par patient et sous-échantillonnage du train.

Ordre des opérations (important) :
1. toutes les features sont calculées sur la grille complète de chaque patient, pour que
   chaque bloc ait bien tous ses voisins et son symétrique ;
2. découpage train / test par patient (stratifié sur le volume de lésion), plis de validation
   croisée attribués aux patients du train ;
3. sous-échantillonnage des blocs sains dans le train seulement ; le test garde la
   distribution réelle des classes.

Features :
- int_norm       : intensité normalisée par patient (z-score sur les blocs de cerveau)
- moy6, std6     : moyenne et écart-type des 6 voisins directs ; contraste6 = int_norm - moy6
- moy_r2         : moyenne des 12 voisins à distance 2 sur les trois axes ; contraste_r2
- n_voisins      : nombre de voisins directs présents (faible en bordure du cerveau)
- asym, asym_moy6: différence avec le bloc symétrique dans l'autre hémisphère
- pos_lateral, pos_ap, pos_is : position relative dans le cerveau
- frac_cerveau   : proportion de cerveau dans le bloc (bordures)

Usage : python -m src.features [--comparer-voisinage]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src import config

log = config.get_logger("features")

COLONNES_FEATURES = [
    "int_norm", "moy6", "std6", "contraste6", "moy_r2", "contraste_r2", "n_voisins",
    "asym", "asym_moy6", "pos_lateral", "pos_ap", "pos_is", "frac_cerveau",
]
AXES = ("x", "y", "z")
DECALAGES_6 = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]


# --- Normalisation -----------------------------------------------------------
def est_cerveau(prefixe: str = "") -> F.Column:
    return (F.col(prefixe + "frac_cerveau") >= config.SEUIL_CERVEAU) & (F.col(prefixe + "intensite") > 0)


def normaliser(voxels: DataFrame) -> DataFrame:
    """z-score par patient. Les statistiques (une ligne par patient) sont jointes en broadcast."""
    stats = (voxels.filter(est_cerveau())
             .groupBy("patient_id")
             .agg(F.avg("intensite").alias("mu"), F.stddev("intensite").alias("sigma")))
    return (voxels.join(F.broadcast(stats), "patient_id")
            .withColumn("int_norm", ((F.col("intensite") - F.col("mu")) / F.col("sigma")).cast("float"))
            .drop("mu", "sigma"))


# --- Voisinage : trois implémentations comparées -----------------------------
def voisinage_fenetres(df: DataFrame, col: str = "int_norm", rayon2: bool = True) -> DataFrame:
    """Voisins avec trois fenêtres (une par axe), centrées sur le bloc.

    - rangeBetween porte sur la valeur de la coordonnée (et non sur le rang de la ligne) :
      un bloc absent (hors cerveau) n'est jamais remplacé par un bloc plus lointain ;
    - somme des 6 voisins = somme des trois fenêtres [-1, 1] - 3 x valeur du bloc ;
    - toutes les fenêtres sont posées dans un seul select : Spark regroupe alors les
      expressions de même partitionnement dans un seul opérateur Window (3 shuffles au lieu
      de 6 quand elles sont ajoutées par des withColumn successifs, voir explain()).
    """
    v = F.col(col)
    rayons = (1, 2) if rayon2 else (1,)
    exprs = []
    for axe in AXES:
        autres = [a for a in AXES if a != axe]
        base = Window.partitionBy("patient_id", *autres).orderBy(axe)
        for r in rayons:
            w = base.rangeBetween(-r, r)
            exprs += [F.sum(v).over(w).alias(f"_s{r}{axe}"), F.count(v).over(w).alias(f"_n{r}{axe}")]
            if r == 1:
                exprs.append(F.sum(v * v).over(w).alias(f"_q1{axe}"))
    out = df.select("*", *exprs)

    def total(prefixe):   # somme sur les trois axes
        return sum(F.col(f"{prefixe}{a}") for a in AXES)

    out = (out.withColumn("n_voisins", (total("_n1") - 3).cast("int"))
              .withColumn("_s6", total("_s1") - 3 * v)
              .withColumn("_q6", total("_q1") - 3 * v * v))
    if rayon2:
        out = out.withColumn("_s12", total("_s2") - 3 * v).withColumn("_n12", total("_n2") - 3)
    out = out.drop(*[f"_{k}{r}{a}" for k in "snq" for r in rayons for a in AXES])
    return _finaliser_voisinage(out, col, rayon2)


def voisinage_explode(df: DataFrame, col: str = "int_norm", rayon2: bool = False) -> DataFrame:
    """Voisins par jointure : chaque bloc « envoie » sa valeur à ses voisins (explode),
    on agrège par coordonnée cible puis on joint le résultat à la table.
    Avec rayon2, chaque bloc émet 12 lignes (distances 1 et 2 sur chaque axe) au lieu de 6."""
    distances = (1, 2) if rayon2 else (1,)
    cibles = F.array(*[
        F.struct((F.col("x") + d * dx).alias("cx"), (F.col("y") + d * dy).alias("cy"),
                 (F.col("z") + d * dz).alias("cz"), F.lit(d).alias("d"))
        for d in distances for dx, dy, dz in DECALAGES_6])
    proche = F.col("c.d") == 1
    aggs = [F.sum(F.when(proche, F.col("v"))).alias("_s6"), F.count(F.when(proche, F.col("v"))).alias("n_voisins"),
            F.sum(F.when(proche, F.col("v") * F.col("v"))).alias("_q6")]
    if rayon2:
        aggs += [F.sum("v").alias("_s12"), F.count("v").alias("_n12")]
    recus = (df.select("patient_id", F.explode(cibles).alias("c"), F.col(col).alias("v"))
             .groupBy("patient_id", F.col("c.cx").alias("x"), F.col("c.cy").alias("y"), F.col("c.cz").alias("z"))
             .agg(*aggs))
    out = (df.join(recus, ["patient_id", "x", "y", "z"], "left")
             .withColumn("n_voisins", F.coalesce("n_voisins", F.lit(0)).cast("int")))
    if rayon2:
        out = out.withColumn("_n12", F.coalesce("_n12", F.lit(0)))
    return _finaliser_voisinage(out, col, rayon2)


def voisinage_six_jointures(df: DataFrame, col: str = "int_norm") -> DataFrame:
    """6 voisins par six jointures gauches successives sur les coordonnées décalées."""
    out = df
    base = df.select("patient_id", "x", "y", "z", F.col(col).alias("_v"))
    for i, (dx, dy, dz) in enumerate(DECALAGES_6):
        voisin = base.select("patient_id", (F.col("x") - dx).alias("x"), (F.col("y") - dy).alias("y"),
                             (F.col("z") - dz).alias("z"), F.col("_v").alias(f"_v{i}"))
        out = out.join(voisin, ["patient_id", "x", "y", "z"], "left")
    vals = [F.col(f"_v{i}") for i in range(6)]
    out = (out.withColumn("n_voisins", sum(F.when(v.isNotNull(), 1).otherwise(0) for v in vals).cast("int"))
              .withColumn("_s6", sum(F.coalesce(v, F.lit(0.0)) for v in vals))
              .withColumn("_q6", sum(F.coalesce(v * v, F.lit(0.0)) for v in vals))
              .drop(*[f"_v{i}" for i in range(6)]))
    return _finaliser_voisinage(out, col, rayon2=False)


def _finaliser_voisinage(df: DataFrame, col: str, rayon2: bool) -> DataFrame:
    """Moyenne, écart-type et contraste ; un bloc sans voisin prend sa propre valeur."""
    v = F.col(col)
    n = F.col("n_voisins")
    moy = F.when(n > 0, F.col("_s6") / n).otherwise(v)
    var = F.when(n > 0, F.col("_q6") / n - moy * moy).otherwise(0.0)
    out = (df.withColumn("moy6", moy.cast("float"))
             .withColumn("std6", F.sqrt(F.greatest(var, F.lit(0.0))).cast("float"))
             .withColumn("contraste6", (v - F.col("moy6")).cast("float")))
    if rayon2:
        moy2 = F.when(F.col("_n12") > 0, F.col("_s12") / F.col("_n12")).otherwise(v)
        out = (out.withColumn("moy_r2", moy2.cast("float"))
                  .withColumn("contraste_r2", (v - F.col("moy_r2")).cast("float"))
                  .drop("_s12", "_n12"))
    return out.drop("_s6", "_q6")


# --- Position et symétrie ----------------------------------------------------
def _coord(axe_col: str) -> F.Column:
    """Coordonnée de grille le long de l'axe dont l'indice (0, 1, 2) est dans la colonne axe_col."""
    a = F.col(axe_col)
    return F.when(a == 0, F.col("x")).when(a == 1, F.col("y")).otherwise(F.col("z"))


def reperes_patients(df: DataFrame, patients: DataFrame) -> DataFrame:
    """Par patient : plan médian (centre du cerveau sur l'axe gauche-droite) et étendue sur chaque axe."""
    orient = patients.select("patient_id", "axe_lr", "axe_ap", "sens_ap", "axe_is", "sens_is")
    cerveau = df.filter(est_cerveau()).join(F.broadcast(orient), "patient_id")
    return (cerveau.groupBy("patient_id", "axe_lr", "axe_ap", "sens_ap", "axe_is", "sens_is")
            .agg(F.avg(_coord("axe_lr")).alias("centre_lr"),
                 F.min(_coord("axe_lr")).alias("min_lr"), F.max(_coord("axe_lr")).alias("max_lr"),
                 F.min(_coord("axe_ap")).alias("min_ap"), F.max(_coord("axe_ap")).alias("max_ap"),
                 F.min(_coord("axe_is")).alias("min_is"), F.max(_coord("axe_is")).alias("max_is")))


def ajouter_positions(df: DataFrame, reperes: DataFrame) -> DataFrame:
    """Positions relatives dans [0, 1] ; pos_lateral vaut 0 sur le plan médian et 1 au bord."""
    def relative(axe: str, sens: str | None) -> F.Column:
        p = (_coord(f"axe_{axe}") - F.col(f"min_{axe}")) / F.greatest(F.col(f"max_{axe}") - F.col(f"min_{axe}"), F.lit(1))
        return F.when(F.col(sens) < 0, 1 - p).otherwise(p) if sens else p

    demi_largeur = F.greatest(F.col("centre_lr") - F.col("min_lr"), F.col("max_lr") - F.col("centre_lr"), F.lit(1.0))
    lateral = F.abs(_coord("axe_lr") - F.col("centre_lr")) / demi_largeur
    return (df.join(F.broadcast(reperes), "patient_id")
              .withColumn("pos_lateral", F.least(lateral, F.lit(1.0)).cast("float"))
              .withColumn("pos_ap", relative("ap", "sens_ap").cast("float"))
              .withColumn("pos_is", relative("is", "sens_is").cast("float")))


def ajouter_symetrie(df: DataFrame) -> DataFrame:
    """Différence avec le bloc symétrique par rapport au plan médian (même ligne, autre hémisphère).

    Le symétrique est obtenu par jointure sur les coordonnées miroir. S'il est absent
    (hors cerveau), l'asymétrie vaut 0.
    """
    lr = _coord("axe_lr")
    miroir = F.round(2 * F.col("centre_lr") - lr).cast("int")
    gauche = (df.withColumn("sx", F.when(F.col("axe_lr") == 0, miroir).otherwise(F.col("x")))
                .withColumn("sy", F.when(F.col("axe_lr") == 1, miroir).otherwise(F.col("y")))
                .withColumn("sz", F.when(F.col("axe_lr") == 2, miroir).otherwise(F.col("z"))))
    droite = df.select(F.col("patient_id").alias("mp"), F.col("x").alias("mx"), F.col("y").alias("my"),
                       F.col("z").alias("mz"), F.col("int_norm").alias("int_sym"), F.col("moy6").alias("moy6_sym"))
    cle = ((F.col("patient_id") == F.col("mp")) & (F.col("sx") == F.col("mx"))
           & (F.col("sy") == F.col("my")) & (F.col("sz") == F.col("mz")))
    return (gauche.join(droite, cle, "left")
            .withColumn("asym", F.coalesce(F.col("int_norm") - F.col("int_sym"), F.lit(0.0)).cast("float"))
            .withColumn("asym_moy6", F.coalesce(F.col("moy6") - F.col("moy6_sym"), F.lit(0.0)).cast("float"))
            .drop("sx", "sy", "sz", "mp", "mx", "my", "mz", "int_sym", "moy6_sym"))


def calculer_voisinage(voxels: DataFrame) -> DataFrame:
    """Intensité normalisée et features de voisinage (les fenêtres), sur la grille complète."""
    df = normaliser(voxels)
    if config.VOISINAGE_METHODE == "explode":
        return voisinage_explode(df, rayon2=True)
    return voisinage_fenetres(df, rayon2=True)


def completer_features(voisinage: DataFrame, patients: DataFrame) -> DataFrame:
    """Positions relatives et symétrie à partir du voisinage, puis les colonnes finales."""
    reperes = reperes_patients(voisinage, patients)
    df = ajouter_positions(voisinage, reperes)
    df = ajouter_symetrie(df)
    return df.select("patient_id", "x", "y", "z", *COLONNES_FEATURES, "label")


def construire_features(voxels: DataFrame, patients: DataFrame) -> DataFrame:
    """Toutes les features, calculées sur la grille complète (avant tout sous-échantillonnage)."""
    return completer_features(calculer_voisinage(voxels), patients)


@contextlib.contextmanager
def features_en_cache(voxels: DataFrame, patients: DataFrame):
    """Comme construire_features, avec le voisinage en cache pendant le bloc with.

    Les deux branches de la jointure de symétrie lisent le voisinage. Sans cache, Spark
    recalcule les 3 fenêtres dans chaque branche : 6 Window dans le plan exécuté, contre 3,
    calculées une seule fois, avec le cache. Mesuré sur les 40 patients (médiane de 3) :
    45,6 s sans cache, 36,6 s avec. Le cache est libéré à la sortie du bloc.
    """
    voisinage = calculer_voisinage(voxels).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        yield completer_features(voisinage, patients)
    finally:
        voisinage.unpersist()


# --- Découpage et sous-échantillonnage ---------------------------------------
def classe_volume(vol_ml: float) -> int:
    return int(np.digitize(vol_ml, [1, 10, 50]))   # 0 : < 1 mL ... 3 : >= 50 mL


def decouper_patients(patients: pd.DataFrame, part_test: float = config.PART_TEST,
                      n_folds: int = config.N_FOLDS, seed: int = config.SEED) -> pd.DataFrame:
    """Découpage train / test par patient, stratifié sur la classe de volume de lésion.

    Les patients du train reçoivent un pli (0..n_folds-1), lui aussi stratifié, pour une
    validation croisée qui ne mélange jamais les blocs d'un même patient entre deux plis.
    """
    rng = np.random.default_rng(seed)
    d = patients[["patient_id", "vol_lesion_ml"]].sort_values("patient_id").reset_index(drop=True)
    d["classe"] = d["vol_lesion_ml"].map(classe_volume)
    d["split"], d["fold"] = "train", -1
    rang_train = 0
    for _, groupe in d.groupby("classe"):
        idx = rng.permutation(groupe.index.to_numpy())
        n_test = int(round(len(idx) * part_test))
        d.loc[idx[:n_test], "split"] = "test"
        for i in idx[n_test:]:
            d.loc[i, "fold"] = rang_train % n_folds
            rang_train += 1
    return d[["patient_id", "classe", "split", "fold"]]


def sous_echantillonner(train: DataFrame, ratio: float = config.RATIO_SAIN_LESION,
                        seed: int = config.SEED) -> tuple[DataFrame, float]:
    """Garde tous les blocs de lésion et une fraction des blocs sains (ratio sains / lésion visé)."""
    comptes = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}   # 2 lignes
    fraction = min(1.0, ratio * comptes.get(1, 0) / max(comptes.get(0, 1), 1))
    return train.sampleBy("label", fractions={0: fraction, 1: 1.0}, seed=seed), fraction


# --- Comparaison des méthodes de voisinage -----------------------------------
def plan_physique(df: DataFrame) -> str:
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        df.explain(mode="formatted")
    return tampon.getvalue()


def _sans_sous_plans_caches(arbre: str) -> str:
    """Retire de l'arbre les sous-plans affichés sous un InMemoryTableScan (calcul déjà en cache)."""
    def indentation(ligne):
        m = re.search(r"[A-Za-z*]", ligne)
        return m.start() if m else 0
    gardees, seuil = [], None
    for ligne in arbre.splitlines():
        if seuil is not None:
            if indentation(ligne) > seuil:
                continue
            seuil = None
        gardees.append(ligne)
        if "InMemoryTableScan" in ligne:
            seuil = indentation(ligne)
    return "\n".join(gardees)


def compter_operateurs(plan: str) -> dict:
    """Nombre d'opérateurs dans l'arbre du plan formaté (hors sous-plans mis en cache)."""
    arbre = plan.split("\n\n")[0]   # le plan formaté commence par l'arbre, puis le détail des nœuds
    if "== Final Plan ==" in arbre:     # après exécution, AQE affiche le plan final puis le plan initial
        arbre = arbre.split("== Final Plan ==")[1].split("== Initial Plan ==")[0]
    arbre = _sans_sous_plans_caches(arbre)
    def n(motif): return len(re.findall(motif, arbre))
    return {"exchange": n(r"Exchange"), "sort": n(r"\bSort\b"), "window": n(r"\bWindow\b"),
            "sort_merge_join": n(r"SortMergeJoin"), "broadcast_join": n(r"BroadcastHashJoin"),
            "hash_aggregate": n(r"HashAggregate"), "generate": n(r"Generate")}


def comparer_voisinage(spark, base: DataFrame, dossier_plans: Path, repetitions: int = 3) -> pd.DataFrame:
    """Compare les méthodes de voisinage : opérateurs du plan, temps médian et résultat identique.

    - les méthodes sont exécutées à tour de rôle (A B C D, puis A B C D...) pour que le
      préchauffage de la JVM et le cache disque ne favorisent pas l'une d'elles ;
    - le DataFrame est reconstruit à chaque mesure et un GC est demandé à la JVM ensuite :
      les fichiers de shuffle d'une mesure peuvent alors être supprimés par Spark avant la
      suivante (avec les 5 DataFrames gardés en mémoire, le disque s'est rempli) ;
    - la variante la plus lourde (explode à 12 lignes par bloc, ~95 millions de lignes à
      échanger) n'est mesurée qu'une fois.
    """
    dossier_plans.mkdir(parents=True, exist_ok=True)
    methodes = {   # nom -> (fonction, nombre de mesures)
        "fenetres, 6 voisins": (lambda d: voisinage_fenetres(d, rayon2=False), repetitions),
        "explode + jointure, 6 voisins": (lambda d: voisinage_explode(d, rayon2=False), repetitions),
        "6 jointures successives, 6 voisins": (voisinage_six_jointures, repetitions),
        "fenetres, 6 + 12 voisins": (lambda d: voisinage_fenetres(d, rayon2=True), repetitions),
        "explode + jointure, 6 + 12 voisins": (lambda d: voisinage_explode(d, rayon2=True), 1),
    }
    infos = {}
    for nom, (fn, _) in methodes.items():
        plan = plan_physique(fn(base).select("moy6", "n_voisins"))
        fichier = dossier_plans / f"voisinage_{re.sub(r'[^a-z0-9]+', '_', nom).strip('_')}.txt"
        fichier.write_text(plan, encoding="utf-8")
        infos[nom] = {"operateurs": compter_operateurs(plan), "plan": fichier.name, "durees": []}

    for rep in range(repetitions):
        for nom, (fn, n_mesures) in methodes.items():
            if rep >= n_mesures:
                continue
            info = infos[nom]
            debut = time.perf_counter()
            # l'agrégat force le calcul de toutes les lignes et sert de somme de contrôle
            r = fn(base).agg(F.count("*").alias("n"), F.sum("n_voisins").alias("total_voisins"),
                             F.round(F.sum("moy6"), 1).alias("somme_moy6")).first()
            info["durees"].append(time.perf_counter() - debut)
            info["controle"] = r.asDict()
            log.info("Mesure %d, %s : %.1f s", rep + 1, nom, info["durees"][-1])
            spark.sparkContext._jvm.System.gc()   # laisse le ContextCleaner supprimer les shuffles

    lignes = []
    for nom, info in infos.items():
        lignes.append({"methode": nom, "duree_mediane_s": round(float(np.median(info["durees"])), 1),
                       "durees_s": " / ".join(f"{d:.1f}" for d in info["durees"]),
                       **info["operateurs"], **info["controle"], "plan": info["plan"]})
    return pd.DataFrame(lignes)


# --- Programme principal -----------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Features, découpage par patient, sous-échantillonnage")
    parser.add_argument("--comparer-voisinage", action="store_true",
                        help="compare les trois méthodes de calcul des voisins (plans et temps)")
    parser.add_argument("--comparaison-seule", action="store_true",
                        help="avec --comparer-voisinage : s'arrêter après la comparaison")
    parser.add_argument("--repetitions", type=int, default=3, help="mesures par méthode dans la comparaison")
    parser.add_argument("--limite", type=int, default=None, help="ne garder que les N premiers patients (essai)")
    args = parser.parse_args()

    spark = config.get_spark()
    voxels = spark.read.parquet(str(config.VOXELS_DIR))
    patients = spark.read.parquet(str(config.PATIENTS_DIR))
    if args.limite:
        ids = [r.patient_id for r in patients.select("patient_id").orderBy("patient_id").limit(args.limite).collect()]
        voxels = voxels.filter(F.col("patient_id").isin(ids))
        patients = patients.filter(F.col("patient_id").isin(ids))
        log.info("Essai limité à %d patients : %s", len(ids), ids)

    if args.comparer_voisinage:
        # base commune mise en cache : on ne compare que le calcul du voisinage
        base = normaliser(voxels).select("patient_id", "x", "y", "z", "int_norm").cache()
        log.info("Base de comparaison : %d blocs (mise en cache)", base.count())
        comp = comparer_voisinage(spark, base, config.REPORTS_DIR / "plans", args.repetitions)
        comp.insert(1, "n_patients", patients.count())
        comp.to_csv(config.REPORTS_DIR / "comparaison_voisinage.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            log.info("Comparaison des méthodes de voisinage :\n%s", comp.drop(columns="plan").to_string(index=False))
        base.unpersist()
        if args.comparaison_seule:
            config.stop_spark()
            return

    # 1. features sur la grille complète, voisinage en cache (lu par les deux branches de la symétrie)
    debut = time.perf_counter()
    plans_dir = config.REPORTS_DIR / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    (plans_dir / "features_complet.txt").write_text(plan_physique(construire_features(voxels, patients)),
                                                    encoding="utf-8")   # plan sans cache, pour comparaison
    complet_dir = config.FEATURES_DIR / "complet"
    with features_en_cache(voxels, patients) as features:
        (plans_dir / "features_complet_cache.txt").write_text(plan_physique(features), encoding="utf-8")
        features.write.mode("overwrite").partitionBy("patient_id").parquet(str(complet_dir))
    log.info("Features calculées sur la grille complète en %.1f s : %s", time.perf_counter() - debut, complet_dir)
    features = spark.read.parquet(str(complet_dir))

    nuls = features.select([F.sum((F.col(c).isNull() | F.isnan(c)).cast("int")).alias(c) for c in COLONNES_FEATURES]).first()
    if any(nuls[c] for c in COLONNES_FEATURES):
        raise ValueError(f"Valeurs manquantes ou NaN dans les features : {nuls.asDict()}")

    # 2. découpage par patient
    split = decouper_patients(patients.select("patient_id", "vol_lesion_ml").toPandas())   # 40 lignes
    split.to_csv(config.DATA_DIR / "split_patients.csv", index=False)
    log.info("Découpage : %d patients en train (plis %s), %d en test",
             (split.split == "train").sum(), split[split.split == "train"].fold.value_counts().sort_index().tolist(),
             (split.split == "test").sum())
    split_sdf = F.broadcast(spark.createDataFrame(split[["patient_id", "split", "fold"]]))
    avec_split = features.join(split_sdf, "patient_id")

    # 3. sous-échantillonnage du train uniquement
    train_complet = avec_split.filter(F.col("split") == "train").drop("split")
    test = avec_split.filter(F.col("split") == "test").drop("split", "fold")
    train, fraction = sous_echantillonner(train_complet)
    train.write.mode("overwrite").partitionBy("patient_id").parquet(str(config.FEATURES_DIR / "train"))
    test.write.mode("overwrite").partitionBy("patient_id").parquet(str(config.FEATURES_DIR / "test"))

    # bilan des classes avant et après
    def bilan(df, nom):
        r = df.agg(F.count("*").alias("n"), F.sum("label").alias("n_lesion"),
                   F.countDistinct("patient_id").alias("n_patients")).first()
        n_lesion = r["n_lesion"] or 0
        return {"jeu": nom, "patients": r["n_patients"], "blocs": r["n"], "blocs_lesion": n_lesion,
                "pct_lesion": round(100 * n_lesion / r["n"], 2) if r["n"] else 0.0}
    train = spark.read.parquet(str(config.FEATURES_DIR / "train"))
    test = spark.read.parquet(str(config.FEATURES_DIR / "test"))
    bilans = pd.DataFrame([bilan(train_complet, "train avant sous-échantillonnage"),
                           bilan(train, "train après sous-échantillonnage"), bilan(test, "test (non modifié)")])
    bilans.to_csv(config.REPORTS_DIR / "bilan_split.csv", index=False)
    # la fraction sert à l'étape 6 pour corriger les probabilités du sous-échantillonnage
    (config.FEATURES_DIR / "echantillonnage.json").write_text(json.dumps(
        {"fraction_sains_train": fraction, "ratio_sain_lesion": config.RATIO_SAIN_LESION, "seed": config.SEED},
        indent=2), encoding="utf-8")
    log.info("Fraction de blocs sains gardée dans le train : %.4f", fraction)
    log.info("Bilan des jeux :\n%s", bilans.to_string(index=False))

    # moyenne de chaque feature par classe (sur le test : distribution réelle)
    moyennes = (test.groupBy("label").agg(*[F.round(F.avg(c), 3).alias(c) for c in COLONNES_FEATURES])
                .orderBy("label").toPandas().set_index("label").T)
    moyennes.columns = ["sain", "lesion"]
    moyennes.to_csv(config.REPORTS_DIR / "features_par_classe.csv")
    log.info("Moyenne des features par classe (test) :\n%s", moyennes.to_string())
    config.stop_spark()


if __name__ == "__main__":
    config.lancer(main)
