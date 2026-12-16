"""Tests de l'étape 6 : Transformer personnalisé, métriques, seuil corrigé, validation croisée par patient."""
import numpy as np
import pandas as pd
import pytest
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from src import modelisation
from src.features import COLONNES_FEATURES


def test_ecreteur_borne_et_se_sauvegarde(spark, tmp_path):
    df = spark.createDataFrame([(-12.0, 3.0, 0.7), (8.0, -1.0, 0.2)], "a double, b double, c double")
    ecr = modelisation.Ecreteur(inputCols=["a", "b"], borne=5.0)
    res = ecr.transform(df).collect()
    assert [r.a for r in res] == [-5.0, 5.0]
    assert [r.b for r in res] == [3.0, -1.0]
    assert [r.c for r in res] == [0.7, 0.2]          # colonne non listée : inchangée

    chemin = str(tmp_path / "pipeline")
    PipelineModel(stages=[ecr]).write().overwrite().save(chemin)
    recharge = PipelineModel.load(chemin)
    etape = recharge.stages[0]
    assert isinstance(etape, modelisation.Ecreteur)
    assert etape.getBorne() == 5.0 and etape.getInputCols() == ["a", "b"]


def test_seuil_corrige():
    # f = 1 : pas de sous-échantillonnage, seuil inchangé
    assert modelisation.seuil_corrige(1.0) == pytest.approx(0.5)
    # 7 % des sains gardés : cotes divisées par 0,07, seuil relevé
    assert modelisation.seuil_corrige(0.07) == pytest.approx(1 / 1.07)


def test_scores_seuil():
    s = modelisation.scores_seuil(tp=8, fp=2, fn=8, tn=82)
    assert s["precision"] == pytest.approx(0.8)
    assert s["rappel"] == pytest.approx(0.5)
    assert s["dice"] == pytest.approx(16 / 26)
    assert s["dice"] == pytest.approx(s["f1"])      # Dice = F1 de la classe lésion
    assert modelisation.scores_seuil(0, 0, 0, 10)["dice"] == 1.0   # rien à trouver, rien prédit


def test_evaluer_global_et_par_patient(spark):
    lignes = [  # patient, label, probabilité de lésion
        ("a", 1, 0.9), ("a", 1, 0.6), ("a", 0, 0.7), ("a", 0, 0.1),
        ("b", 1, 0.95), ("b", 0, 0.2), ("b", 0, 0.3), ("b", 0, 0.05),
    ]
    schema = StructType([StructField("patient_id", StringType()), StructField("label", IntegerType()),
                         StructField("probability", VectorUDT())])
    df = spark.createDataFrame([(p, l, Vectors.dense([1 - q, q])) for p, l, q in lignes], schema)
    res, dices = modelisation.evaluer(df, {"0.5": 0.5, "haut": 0.8})
    r05 = res.set_index("seuil_nom").loc["0.5"]
    # seuil 0,5 : tp = 3, fp = 1, fn = 0
    assert r05["dice"] == pytest.approx(6 / 7, abs=1e-4)
    assert r05["rappel"] == pytest.approx(1.0)
    rh = res.set_index("seuil_nom").loc["haut"]
    # seuil 0,8 : tp = 2 (0,9 et 0,95), fn = 1 (0,6), fp = 0
    assert rh["precision"] == pytest.approx(1.0) and rh["rappel"] == pytest.approx(2 / 3, abs=1e-4)
    d = dices[dices.seuil_nom == "haut"].set_index("patient_id")["dice"]
    assert d["a"] == pytest.approx(2 / 3, abs=1e-4) and d["b"] == pytest.approx(1.0)
    assert 0.5 < r05["auc_roc"] <= 1.0


def test_validation_croisee_par_patient(spark):
    """Pipeline complet (Ecreteur compris) et plis par patient sur des données synthétiques."""
    rng = np.random.default_rng(0)
    lignes = []
    for i in range(6):
        for _ in range(40):
            label = int(rng.uniform() < 0.3)
            vals = rng.normal(size=len(COLONNES_FEATURES)) + 1.5 * label   # classes séparables
            lignes.append((f"p{i}", i % 2, label, *[float(v) for v in vals]))
    colonnes = ", ".join(f"{c} double" for c in COLONNES_FEATURES)
    df = spark.createDataFrame(lignes, f"patient_id string, fold int, label int, {colonnes}")
    clf = LogisticRegression(featuresCol="features", labelCol="label", maxIter=20)
    grille = ParamGridBuilder().addGrid(clf.regParam, [0.01, 0.1]).build()
    modele, metriques, _, carte = modelisation.entrainer(df, clf, grille, n_folds=2)
    assert len(metriques) == 2 and max(metriques) > 0.7
    assert carte == grille[int(np.argmax(metriques))]
    assert isinstance(modele.stages[0], modelisation.Ecreteur)
    assert modelisation.params_choisis(modele, grille).keys() == {"regParam"}
    imp = modelisation.importances(modele)
    assert list(imp.index) == COLONNES_FEATURES and imp.sum() == pytest.approx(1.0)

    # seuil hors pli : chaque pli est prédit par un modèle qui ne l'a pas vu
    seuil, dice = modelisation.seuil_hors_pli(df, df, clf, carte, plis=[0, 1])
    assert 0.0 <= seuil < 1.0 and dice > 0.5


def test_meilleur_seuil_dice():
    # 10 classes : lésions dans les classes 7 à 9, sains dans 0 à 5, plus 2 sains en classe 8
    hist = pd.DataFrame({"bin": [7, 8, 9, 8] + list(range(6)), "label": [1, 1, 1, 0] + [0] * 6,
                         "count": [5, 5, 5, 2] + [10] * 6})
    seuil, dice = modelisation.meilleur_seuil_dice(hist, n_bins=10)
    assert seuil == pytest.approx(0.7)               # coupe juste sous les lésions
    assert dice == pytest.approx(30 / 32)            # tp = 15, fp = 2, fn = 0
    # aucune lésion : Dice nul partout, pas d'erreur
    seuil0, dice0 = modelisation.meilleur_seuil_dice(pd.DataFrame({"bin": [1], "label": [0], "count": [3]}), 10)
    assert dice0 == 0.0


def test_histogramme_probas(spark):
    schema = StructType([StructField("label", IntegerType()), StructField("probability", VectorUDT())])
    df = spark.createDataFrame([(1, Vectors.dense([0.0, 1.0])), (0, Vectors.dense([0.95, 0.05])),
                                (0, Vectors.dense([0.94, 0.06]))], schema)
    h = modelisation.histogramme_probas(df, n_bins=10).set_index(["bin", "label"])["count"]
    assert h[(9, 1)] == 1                            # p = 1 rangé dans la dernière classe
    assert h[(0, 0)] == 2


def test_reprise_ignoree_si_signature_differente(tmp_path, monkeypatch):
    import json
    from src import modelisation
    monkeypatch.setattr(modelisation, "REPRISE_DIR", tmp_path)
    assert modelisation.charger_reprise("lr", {"grille": "complete"}) is None   # rien de sauvé
    (tmp_path / "lr").mkdir()
    (tmp_path / "lr" / "bilan.json").write_text(json.dumps({"signature": {"grille": "reduite"}, "bilan": {}}))
    assert modelisation.charger_reprise("lr", {"grille": "complete"}) is None   # autre grille : on recalcule
