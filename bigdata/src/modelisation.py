"""Étape 6 : Spark ML. Comparaison LogisticRegression, RandomForest et GBT.

- Pipeline : Ecreteur (Transformer personnalisé) -> VectorAssembler -> StandardScaler -> classifieur
- CrossValidator + ParamGridBuilder ; les plis sont attribués par patient (foldCol), jamais par bloc
- le meilleur modèle est choisi sur la métrique de validation croisée, pas sur le test
- test : patients jamais vus, distribution réelle des classes (non sous-échantillonnée)
- métriques : Dice (global et moyen par patient), précision, rappel, F1, AUC ROC et AUC PR

Seuil de décision : le train a été rééquilibré en ne gardant qu'une fraction f des blocs sains.
Les probabilités sont donc gonflées pour la classe lésion. Trois seuils sont évalués :
- "0.5"     : seuil naïf ;
- "corrige" : 1 / (1 + f), qui revient à appliquer 0,5 à la probabilité recalée sur la vraie
              proportion de classes (les cotes du modèle valent celles des vraies classes divisées par f) ;
- "hors_pli": seuil qui maximise le Dice sur des prédictions hors pli. Pour chaque pli k, le modèle
              (meilleurs hyperparamètres) est entraîné sur les autres plis rééquilibrés et prédit TOUS les
              blocs des patients du pli k (distribution réelle). Le test n'intervient jamais dans ce choix.
C'est le seuil "hors_pli" qui est sauvegardé avec le meilleur modèle.

Usage : python -m src.modelisation
"""
from __future__ import annotations

import json
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark import keyword_only
from pyspark.ml import Pipeline, PipelineModel, Transformer
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.param.shared import HasInputCols
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src import config
from src.exploration import AQUA, BLEU, ORANGE, TEXTE, TEXTE_2, style_axes
from src.features import COLONNES_FEATURES

log = config.get_logger("modelisation")

# features construites sur des z-scores : ce sont elles que l'on écrête
COLONNES_A_ECRETER = ["int_norm", "moy6", "std6", "contraste6", "moy_r2", "contraste_r2", "asym", "asym_moy6"]
MODELE_DIR = config.MODELS_DIR / "meilleur_modele"


# --- Transformer personnalisé ------------------------------------------------
class Ecreteur(Transformer, HasInputCols, DefaultParamsReadable, DefaultParamsWritable):
    """Borne les colonnes données dans [-borne, borne].

    Quelques blocs ont des z-scores extrêmes (vaisseaux, artefacts de bord) ; sans écrêtage
    ils pèsent beaucoup sur la régression logistique et sur la standardisation.
    Sauvegardé et rechargé avec le pipeline (DefaultParamsWritable / Readable).
    """
    borne = Param(Params._dummy(), "borne", "valeur absolue maximale", typeConverter=TypeConverters.toFloat)

    @keyword_only
    def __init__(self, inputCols=None, borne=5.0):
        super().__init__()
        self._setDefault(borne=5.0)
        self._set(**self._input_kwargs)

    @keyword_only
    def setParams(self, inputCols=None, borne=5.0):
        return self._set(**self._input_kwargs)

    def getBorne(self) -> float:
        return self.getOrDefault(self.borne)

    def _transform(self, df: DataFrame) -> DataFrame:
        b = F.lit(self.getBorne())
        return df.withColumns({c: F.greatest(-b, F.least(b, F.col(c))).cast("float") for c in self.getInputCols()})


# --- Modèles et grilles ------------------------------------------------------
MEMOIRE_ARBRES_MO = 64


def classifieurs() -> dict:
    """Classifieur et grille d'hyperparamètres de chaque modèle comparé."""
    seed = config.SEED
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100)
    # maxMemoryInMB : mémoire des histogrammes de coupure par tâche. Avec 256 Mo (défaut) et 8 tâches
    # en parallèle, le tas de 2 Go du driver déborde (OutOfMemoryError mesuré sur RandomForest).
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=seed, maxMemoryInMB=MEMOIRE_ARBRES_MO,
                                featureSubsetStrategy="sqrt", minInstancesPerNode=5, subsamplingRate=0.8)
    gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=seed, stepSize=0.1, subsamplingRate=0.8,
                        maxMemoryInMB=MEMOIRE_ARBRES_MO)
    if config.GRILLE_MODELES == "reduite":   # essais rapides et tests
        grilles = {"lr": [(lr.regParam, [0.01]), (lr.elasticNetParam, [0.0])],
                   "rf": [(rf.numTrees, [20]), (rf.maxDepth, [6])],
                   "gbt": [(gbt.maxIter, [10]), (gbt.maxDepth, [4])]}
    else:
        grilles = {"lr": [(lr.regParam, [0.001, 0.01, 0.1]), (lr.elasticNetParam, [0.0, 0.5])],
                   "rf": [(rf.numTrees, [50, 100]), (rf.maxDepth, [8, 12])],
                   "gbt": [(gbt.maxIter, [30, 60]), (gbt.maxDepth, [4, 6])]}
    res = {}
    for nom, clf in [("lr", lr), ("rf", rf), ("gbt", gbt)]:
        builder = ParamGridBuilder()
        for param, valeurs in grilles[nom]:
            builder = builder.addGrid(param, valeurs)
        res[nom] = (clf, builder.build())
    return res


NOMS = {"lr": "LogisticRegression", "rf": "RandomForest", "gbt": "GBT"}


def construire_pipeline(clf) -> Pipeline:
    return Pipeline(stages=[
        Ecreteur(inputCols=COLONNES_A_ECRETER, borne=5.0),
        VectorAssembler(inputCols=COLONNES_FEATURES, outputCol="features_brutes"),
        StandardScaler(inputCol="features_brutes", outputCol="features", withMean=True, withStd=True),
        clf,
    ])


def evaluateur() -> BinaryClassificationEvaluator:
    # aire sous la courbe précision-rappel : plus informative que l'AUC ROC quand la lésion est rare
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")


def entrainer(train: DataFrame, clf, grille, n_folds: int):
    """Validation croisée sur les plis par patient.

    Renvoie le meilleur modèle réentraîné sur tout le train, les métriques moyennes de chaque
    combinaison, la durée et la combinaison d'hyperparamètres retenue.
    """
    cv = CrossValidator(estimator=construire_pipeline(clf), estimatorParamMaps=grille, evaluator=evaluateur(),
                        numFolds=n_folds, foldCol="fold", seed=config.SEED, parallelism=1)
    debut = time.perf_counter()
    modele = cv.fit(train)
    metriques = list(modele.avgMetrics)
    carte = grille[int(np.argmax(metriques))]
    return modele.bestModel, metriques, time.perf_counter() - debut, carte


# --- Seuil réglé sur des prédictions hors pli --------------------------------
N_CLASSES_PROBA = 1000   # résolution de la recherche du seuil


def histogramme_probas(predictions: DataFrame, n_bins: int = N_CLASSES_PROBA) -> pd.DataFrame:
    """Comptes par (classe de probabilité, label), calculés dans Spark : au plus 2 x n_bins lignes."""
    p = avec_probabilite(predictions)
    bin_ = F.least(F.floor(F.col("p_lesion") * n_bins), F.lit(n_bins - 1)).cast("int")
    return p.groupBy(bin_.alias("bin"), "label").count().toPandas()


def meilleur_seuil_dice(hist: pd.DataFrame, n_bins: int = N_CLASSES_PROBA) -> tuple[float, float]:
    """Seuil (borne basse d'une classe) qui maximise le Dice global, à partir de l'histogramme.

    Avec le seuil t = b / n_bins, un bloc est prédit lésion si sa classe est >= b :
    tp = lésions dans les classes >= b, fp = sains dans ces classes, fn = lésions en dessous.
    """
    comptes = hist.pivot_table(index="bin", columns="label", values="count", aggfunc="sum", fill_value=0)
    comptes = comptes.reindex(range(n_bins), fill_value=0)
    pos = comptes[1].to_numpy() if 1 in comptes else np.zeros(n_bins)
    neg = comptes[0].to_numpy() if 0 in comptes else np.zeros(n_bins)
    tp = pos[::-1].cumsum()[::-1]          # tp[b] = somme de pos[b:]
    fp = neg[::-1].cumsum()[::-1]
    fn = pos.sum() - tp
    denom = 2 * tp + fp + fn
    dice = np.divide(2 * tp, denom, out=np.zeros(n_bins), where=denom > 0)
    # à Dice égal (classes vides entre deux seuils), on garde le seuil le plus haut : moins de faux positifs
    b = int(n_bins - 1 - np.argmax(dice[::-1]))
    return b / n_bins, float(dice[b])


def seuil_hors_pli(train_equilibre: DataFrame, train_complet: DataFrame, clf, carte, plis: list[int]):
    """Prédictions hors pli sur la distribution réelle, puis seuil qui maximise le Dice."""
    histos = []
    for k in plis:
        estimateur = construire_pipeline(clf.copy(carte))
        modele_k = estimateur.fit(train_equilibre.filter(F.col("fold") != k))
        histos.append(histogramme_probas(modele_k.transform(train_complet.filter(F.col("fold") == k))))
    hist = pd.concat(histos).groupby(["bin", "label"], as_index=False)["count"].sum()
    return meilleur_seuil_dice(hist)


def params_choisis(pipeline_modele: PipelineModel, grille) -> dict:
    clf = pipeline_modele.stages[-1]
    noms = {p.name for carte in grille for p in carte}
    return {p.name: clf.getOrDefault(p) for p in clf.params if p.name in noms}


# --- Évaluation --------------------------------------------------------------
def seuil_corrige(fraction_sains: float) -> float:
    """Seuil sur la probabilité du modèle équivalent à 0,5 sur la probabilité recalée."""
    return 1.0 / (1.0 + fraction_sains)


def avec_probabilite(predictions: DataFrame) -> DataFrame:
    return predictions.withColumn("p_lesion", vector_to_array("probability")[1])


def scores_seuil(tp: float, fp: float, fn: float, tn: float) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    rappel = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    return {"dice": dice, "precision": precision, "rappel": rappel, "f1": f1,
            "specificite": tn / (tn + fp) if tn + fp else 0.0}


def evaluer(predictions: DataFrame, seuils: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métriques globales et Dice par patient, pour chaque seuil (un seul passage par agrégation).

    Sur des blocs, le Dice global est égal au F1 de la classe lésion ; le Dice moyen par
    patient donne le même poids à chaque patient, quelle que soit la taille de sa lésion.
    """
    p = avec_probabilite(predictions).select("patient_id", "label", "p_lesion").cache()
    aggs = []
    for nom, s in seuils.items():
        pred = F.col("p_lesion") >= s
        vrai = F.col("label") == 1
        aggs += [F.sum((pred & vrai).cast("long")).alias(f"tp_{nom}"), F.sum((pred & ~vrai).cast("long")).alias(f"fp_{nom}"),
                 F.sum((~pred & vrai).cast("long")).alias(f"fn_{nom}"), F.sum((~pred & ~vrai).cast("long")).alias(f"tn_{nom}")]
    par_patient = p.groupBy("patient_id").agg(*aggs).toPandas()   # une ligne par patient de test

    auc_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p_lesion",
                                            metricName="areaUnderROC").evaluate(p)
    auc_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p_lesion",
                                           metricName="areaUnderPR").evaluate(p)
    p.unpersist()

    lignes, dices = [], []
    for nom, s in seuils.items():
        tot = {k: float(par_patient[f"{k}_{nom}"].sum()) for k in ("tp", "fp", "fn", "tn")}
        sc = scores_seuil(**tot)
        dice_patients = par_patient.apply(
            lambda r: scores_seuil(*(float(r[f"{k}_{nom}"]) for k in ("tp", "fp", "fn", "tn")))["dice"], axis=1)
        lignes.append({"seuil_nom": nom, "seuil": round(s, 4), **{k: round(v, 4) for k, v in sc.items()},
                       "dice_moyen_patient": round(float(dice_patients.mean()), 4),
                       "auc_roc": round(auc_roc, 4), "auc_pr": round(auc_pr, 4)})
        dices.append(pd.DataFrame({"patient_id": par_patient["patient_id"], "seuil_nom": nom,
                                   "dice": dice_patients.round(4)}))
    return pd.DataFrame(lignes), pd.concat(dices, ignore_index=True)


def importances(pipeline_modele: PipelineModel) -> pd.Series:
    """Importance des features (arbres) ou valeur absolue des coefficients standardisés (LR)."""
    clf = pipeline_modele.stages[-1]
    if hasattr(clf, "featureImportances"):
        valeurs = clf.featureImportances.toArray()
    else:
        valeurs = np.abs(clf.coefficients.toArray())
        valeurs = valeurs / valeurs.sum() if valeurs.sum() else valeurs
    return pd.Series(valeurs, index=COLONNES_FEATURES)


# --- Figures -----------------------------------------------------------------
def fig_comparaison(resultats: pd.DataFrame, seuil_nom: str, chemin) -> None:
    d = resultats[resultats.seuil_nom == seuil_nom]
    metriques = ["dice", "dice_moyen_patient", "precision", "rappel", "auc_pr"]
    etiquettes = ["Dice global", "Dice moyen\npar patient", "Précision", "Rappel", "AUC PR"]
    couleurs = [BLEU, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    largeur = 0.26
    for i, (_, ligne) in enumerate(d.iterrows()):
        x = np.arange(len(metriques)) + (i - 1) * largeur
        barres = ax.bar(x, [ligne[m] for m in metriques], width=largeur - 0.03, color=couleurs[i], label=ligne["modele"])
        ax.bar_label(barres, fmt="%.2f", fontsize=7, color=TEXTE, padding=2)
    ax.set_xticks(np.arange(len(metriques)))
    ax.set_xticklabels(etiquettes, color=TEXTE)
    ax.set_ylim(0, 1.08)
    libelle = {"corrige": "corrigé du sous-échantillonnage", "0.5": "0,5",
               "hors_pli": "réglé hors pli, propre à chaque modèle"}.get(seuil_nom, seuil_nom)
    ax.set_title(f"Comparaison des modèles sur les patients de test (seuil {libelle})", color=TEXTE, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXTE, ncols=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def fig_importances(imp: pd.Series, nom_modele: str, chemin) -> None:
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color=BLEU, height=0.6)
    ax.set_xlabel("Importance relative", color=TEXTE)
    ax.set_title(f"Importance des features ({nom_modele})", color=TEXTE, loc="left")
    style_axes(ax)
    ax.grid(axis="x", color="#e5e5e5")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=TEXTE_2, labelcolor=TEXTE)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# --- Programme principal -----------------------------------------------------
REPRISE_DIR = config.MODELS_DIR / "reprise"   # point de reprise par modèle, supprimé en fin de passage


def sauver_reprise(cle: str, signature: dict, res: pd.DataFrame, dice_p: pd.DataFrame, modele, bilan: dict) -> None:
    """Sauve un modèle terminé : un arrêt par la surveillance ne fait pas tout recommencer."""
    dossier = REPRISE_DIR / cle
    modele.write().overwrite().save(str(dossier / "modele"))
    res.to_csv(dossier / "resultats.csv", index=False)
    dice_p.to_csv(dossier / "dice.csv", index=False)
    (dossier / "bilan.json").write_text(json.dumps({"signature": signature, "bilan": bilan}, default=str),
                                        encoding="utf-8")


def charger_reprise(cle: str, signature: dict):
    """Résultats d'un modèle déjà traité avec les mêmes données et la même grille, sinon None."""
    dossier = REPRISE_DIR / cle
    if not (dossier / "bilan.json").exists():
        return None
    sauve = json.loads((dossier / "bilan.json").read_text(encoding="utf-8"))
    if sauve["signature"] != json.loads(json.dumps(signature, default=str)):
        return None
    return (pd.read_csv(dossier / "resultats.csv"), pd.read_csv(dossier / "dice.csv"),
            PipelineModel.load(str(dossier / "modele")), sauve["bilan"])


def main() -> None:
    spark = config.get_spark()
    train = spark.read.parquet(str(config.FEATURES_DIR / "train")).withColumn("fold", F.col("fold").cast("int"))
    test = spark.read.parquet(str(config.FEATURES_DIR / "test"))
    echant = json.loads((config.FEATURES_DIR / "echantillonnage.json").read_text(encoding="utf-8"))
    seuils = {"0.5": 0.5, "corrige": seuil_corrige(echant["fraction_sains_train"])}
    # patients du train avec TOUS leurs blocs (avant sous-échantillonnage), pour le seuil hors pli
    split = pd.read_csv(config.DATA_DIR / "split_patients.csv")
    plis_patients = spark.createDataFrame(split[split.split == "train"][["patient_id", "fold"]])
    train_complet = (spark.read.parquet(str(config.FEATURES_DIR / "complet"))
                     .join(F.broadcast(plis_patients), "patient_id")
                     .withColumn("fold", F.col("fold").cast("int")))

    plis = sorted(r.fold for r in train.select("fold").distinct().collect())   # quelques valeurs
    if plis != list(range(len(plis))) or len(plis) < 2:
        raise ValueError(f"Plis de validation croisée inattendus : {plis}")
    train = train.persist()
    n_train = train.count()
    log.info("Train : %d blocs, %d plis par patient ; test : %d blocs ; seuil corrigé %.3f (f = %.4f) ; grille %s",
             n_train, len(plis), test.count(), seuils["corrige"], echant["fraction_sains_train"], config.GRILLE_MODELES)

    resultats, dices, modeles, bilan_cv = [], [], {}, []
    signature = {"grille": config.GRILLE_MODELES, "n_train": n_train, "plis": plis, "seed": config.SEED}
    for cle, (clf, grille) in classifieurs().items():
        deja = charger_reprise(cle, signature)
        if deja is not None:
            res, dice_p, modeles[cle], bilan = deja
            resultats.append(res)
            dices.append(dice_p)
            bilan_cv.append(bilan)
            log.info("%s déjà traité lors d'un passage interrompu : repris depuis %s", NOMS[cle], REPRISE_DIR)
            continue
        log.info("Validation croisée %s : %d combinaisons x %d plis", NOMS[cle], len(grille), len(plis))
        modele, metriques_cv, duree, carte = entrainer(train, clf, grille, len(plis))
        choisis = params_choisis(modele, grille)
        meilleure_cv = max(metriques_cv)
        log.info("%s : AUC PR en validation %.4f, paramètres %s (%.0f s)", NOMS[cle], meilleure_cv, choisis, duree)
        debut = time.perf_counter()
        s_hors_pli, dice_hors_pli = seuil_hors_pli(train, train_complet, clf, carte, plis)
        log.info("%s : seuil hors pli %.3f (Dice hors pli %.4f, %.0f s)", NOMS[cle], s_hors_pli, dice_hors_pli,
                 time.perf_counter() - debut)
        seuils_modele = {**seuils, "hors_pli": s_hors_pli}
        res, dice_p = evaluer(modele.transform(test), seuils_modele)
        res.insert(0, "modele", NOMS[cle])
        res["auc_pr_cv"] = round(meilleure_cv, 4)
        res["dice_hors_pli"] = round(dice_hors_pli, 4)
        res["duree_cv_s"] = round(duree, 1)
        dice_p.insert(0, "modele", NOMS[cle])
        resultats.append(res)
        dices.append(dice_p)
        modeles[cle] = modele
        bilan_cv.append({"cle": cle, "auc_pr_cv": meilleure_cv, "params": choisis, "seuil": s_hors_pli,
                         "dice_hors_pli": dice_hors_pli})
        sauver_reprise(cle, signature, res, dice_p, modele, bilan_cv[-1])
    train.unpersist()

    resultats = pd.concat(resultats, ignore_index=True)
    dices = pd.concat(dices, ignore_index=True)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        log.info("Résultats sur les patients de test :\n%s", resultats.to_string(index=False))

    # meilleur modèle : choisi sur la validation croisée uniquement
    meilleur = max(bilan_cv, key=lambda b: b["auc_pr_cv"])
    cle = meilleur["cle"]
    modeles[cle].write().overwrite().save(str(MODELE_DIR))
    test_meilleur = resultats[(resultats.modele == NOMS[cle]) & (resultats.seuil_nom == "hors_pli")].iloc[0]
    meta = {"modele": NOMS[cle], "params": meilleur["params"], "auc_pr_cv": round(meilleur["auc_pr_cv"], 4),
            "seuil": meilleur["seuil"], "origine_seuil": "Dice maximal sur prédictions hors pli",
            "dice_hors_pli": round(meilleur["dice_hors_pli"], 4), "seuil_corrige": seuils["corrige"],
            "fraction_sains_train": echant["fraction_sains_train"], "features": COLONNES_FEATURES,
            "metriques_test": test_meilleur.drop("modele").to_dict()}
    (config.MODELS_DIR / "meilleur_modele.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                                           encoding="utf-8")
    # contrôle : le modèle sauvegardé se recharge (Transformer personnalisé compris)
    recharge = PipelineModel.load(str(MODELE_DIR))
    log.info("Meilleur modèle (validation croisée) : %s, sauvegardé et rechargé (%d étapes) : %s",
             NOMS[cle], len(recharge.stages), MODELE_DIR)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(config.REPORTS_DIR / "resultats_modeles.csv", index=False)
    dices.to_csv(config.REPORTS_DIR / "dice_par_patient.csv", index=False)
    imp = pd.DataFrame({NOMS[k]: importances(m) for k, m in modeles.items()})
    imp.to_csv(config.REPORTS_DIR / "importance_features.csv")
    fig_comparaison(resultats, "hors_pli", config.FIGURES_DIR / "06_comparaison_modeles.png")
    fig_importances(imp[NOMS[cle]], NOMS[cle], config.FIGURES_DIR / "07_importance_features.png")
    log.info("Résultats, Dice par patient et importances dans %s", config.REPORTS_DIR)
    shutil.rmtree(REPRISE_DIR, ignore_errors=True)   # passage complet : plus besoin des points de reprise
    config.stop_spark()


if __name__ == "__main__":
    # on passe par le module importé : sinon Ecreteur est sauvegardé sous « __main__.Ecreteur »
    # et le modèle ne se recharge pas depuis un autre script (streaming)
    from src import modelisation
    config.lancer(modelisation.main)
