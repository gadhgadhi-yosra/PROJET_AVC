"""Tests des fonctions d'exploration (histogramme Spark, z-score, indicateur inter/intra)."""
import pandas as pd
import pytest
from pyspark.sql import functions as F

from src import exploration


def test_histogramme_densite_normalisee(spark):
    df = spark.createDataFrame([("A", 0.05), ("A", 0.15), ("A", 0.16), ("B", 0.5)], "site string, v double")
    h = exploration.histogramme(df, "v", 0.1, "site")
    a = h[h.site == "A"].set_index("bin")
    assert a.loc[0, "count"] == 1 and a.loc[1, "count"] == 2
    # l'aire sous chaque histogramme vaut 1
    for _, g in h.groupby("site"):
        assert (g["densite"] * 0.1).sum() == pytest.approx(1.0)


def test_zscore_par_patient(spark):
    lignes = [("p1", "A", float(i), 0.9, 0) for i in (10, 20, 30)] + \
             [("p2", "B", float(i), 0.9, 0) for i in (1000, 2000, 3000)]
    df = spark.createDataFrame(lignes, "patient_id string, site string, intensite double, frac_cerveau double, label int")
    df.createOrReplaceTempView("cerveau")
    z = exploration.cerveau_zscore(spark).orderBy("patient_id", "intensite").select("z").toPandas()["z"]
    # même z-score pour deux patients dont l'échelle diffère d'un facteur 100
    assert list(z[:3].round(6)) == list(z[3:].round(6)) == [-1.0, 0.0, 1.0]


def test_rapport_inter_intra():
    homogene = pd.DataFrame({"mediane": [0.0, 0.0], "p25": [-1, -1], "p75": [1, 1]})
    heterogene = pd.DataFrame({"mediane": [0.0, 10.0], "p25": [-1, 9], "p75": [1, 11]})
    assert exploration.rapport_inter_intra(homogene) == 0
    assert exploration.rapport_inter_intra(heterogene) > 3
