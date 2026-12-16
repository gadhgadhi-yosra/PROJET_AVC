"""Tests des features : voisinage (3 méthodes), symétrie, positions, cache du voisinage, découpage, sous-échantillonnage."""
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from src import features
from src.ingestion import orientation

SCHEMA = "patient_id string, x int, y int, z int, int_norm float"


def _grille_trouee(seed=0, forme=(5, 4, 3), p_trou=0.25):
    rng = np.random.default_rng(seed)
    vals = rng.normal(size=forme).astype(np.float32)
    present = rng.uniform(size=forme) > p_trou
    lignes = [("p", int(i), int(j), int(k), float(vals[i, j, k]))
              for i, j, k in zip(*np.nonzero(present))]
    return vals, present, lignes


def _voisins_numpy(vals, present, i, j, k, rayon):
    """Valeurs des voisins présents à distance 1..rayon le long de chaque axe."""
    res = []
    for axe in range(3):
        for d in range(1, rayon + 1):
            for s in (-d, d):
                c = [i, j, k]
                c[axe] += s
                if all(0 <= c[a] < vals.shape[a] for a in range(3)) and present[tuple(c)]:
                    res.append(vals[tuple(c)])
    return res


@pytest.mark.parametrize("methode", ["fenetres", "explode", "six_jointures"])
def test_voisinage_identique_au_calcul_direct(spark, methode):
    vals, present, lignes = _grille_trouee()
    df = spark.createDataFrame(lignes, SCHEMA)
    fn = {"fenetres": lambda d: features.voisinage_fenetres(d, rayon2=True),
          "explode": lambda d: features.voisinage_explode(d, rayon2=True),
          "six_jointures": features.voisinage_six_jointures}[methode]
    res = fn(df).toPandas().set_index(["x", "y", "z"])
    for i, j, k in zip(*np.nonzero(present)):
        v = _voisins_numpy(vals, present, i, j, k, 1)
        ligne = res.loc[(i, j, k)]
        assert ligne.n_voisins == len(v)
        attendu = np.mean(v) if v else vals[i, j, k]
        assert ligne.moy6 == pytest.approx(attendu, abs=1e-4)
        assert ligne.std6 == pytest.approx(np.std(v) if v else 0.0, abs=1e-3)
        if methode != "six_jointures":
            v2 = _voisins_numpy(vals, present, i, j, k, 2)
            assert ligne.moy_r2 == pytest.approx(np.mean(v2) if v2 else vals[i, j, k], abs=1e-4)


def test_plan_fenetres_trois_shuffles(spark):
    """Les fenêtres d'un même axe (rayons 1 et 2) partagent un seul opérateur Window."""
    _, _, lignes = _grille_trouee()
    df = spark.createDataFrame(lignes, SCHEMA)
    ops = features.compter_operateurs(features.plan_physique(features.voisinage_fenetres(df, rayon2=True)))
    assert ops["window"] == 3
    assert ops["exchange"] == 3


def test_voisinage_ne_traverse_pas_les_patients(spark):
    df = spark.createDataFrame([("a", 0, 0, 0, 1.0), ("b", 1, 0, 0, 5.0)], SCHEMA)
    res = features.voisinage_fenetres(df).toPandas()
    assert (res.n_voisins == 0).all()


def _patient_symetrique(spark, axcodes="RAS"):
    """Hémisphères identiques en miroir (axe x, centre 3.5), sauf une lésion sombre en x=1."""
    lignes = []
    for x in range(8):
        for y in range(3):
            for z in range(2):
                v = float(y + z) if (x, y, z) != (1, 1, 1) else -5.0
                lignes.append(("p", x, y, z, 1.0, 100.0, v, 0))
    voxels = spark.createDataFrame(lignes, "patient_id string, x int, y int, z int, frac_cerveau float, "
                                           "intensite float, int_norm float, label int")
    o = orientation(axcodes)
    patients = spark.createDataFrame([("p", o["axe_lr"], o["axe_ap"], o["sens_ap"], o["axe_is"], o["sens_is"])],
                                     "patient_id string, axe_lr int, axe_ap int, sens_ap int, axe_is int, sens_is int")
    return voxels, patients


def test_asymetrie_signale_la_lesion_et_son_miroir(spark):
    voxels, patients = _patient_symetrique(spark)
    df = features.voisinage_fenetres(voxels)
    df = features.ajouter_positions(df, features.reperes_patients(df, patients))
    res = features.ajouter_symetrie(df).toPandas().set_index(["x", "y", "z"])
    assert res.loc[(1, 1, 1), "asym"] == pytest.approx(-7.0)    # -5 face à 2 dans l'autre hémisphère
    assert res.loc[(6, 1, 1), "asym"] == pytest.approx(7.0)     # le miroir voit l'écart inverse
    autres = res.drop(index=[(1, 1, 1), (6, 1, 1)])
    assert (autres["asym"].abs() < 1e-6).all()


def test_positions_relatives(spark):
    voxels, patients = _patient_symetrique(spark, axcodes="LPS")   # axe y orienté vers l'arrière
    df = features.voisinage_fenetres(voxels)
    res = features.ajouter_positions(df, features.reperes_patients(df, patients)).toPandas()
    assert res.pos_lateral.min() == pytest.approx(0.5 / 3.5)
    assert res.pos_lateral.max() == pytest.approx(1.0)
    # sens_ap = -1 : y = 0 est le plus antérieur, donc pos_ap = 1
    assert res[res.y == 0].pos_ap.unique().tolist() == [1.0]
    assert res[res.z == 1].pos_is.unique().tolist() == [1.0]


def test_orientation():
    # LAS : l'axe 0 croît vers la gauche (sens -1 par rapport à R)
    assert orientation("LAS") == {"axe_lr": 0, "sens_lr": -1, "axe_ap": 1, "sens_ap": 1, "axe_is": 2, "sens_is": 1}
    assert orientation("ASL")["axe_lr"] == 2 and orientation("ASL")["sens_lr"] == -1
    assert orientation("RPI")["sens_ap"] == -1 and orientation("RPI")["sens_is"] == -1


def test_decoupage_par_patient():
    rng = np.random.default_rng(0)
    patients = pd.DataFrame({"patient_id": [f"p{i:02d}" for i in range(40)],
                             "vol_lesion_ml": rng.lognormal(2, 1.5, 40)})
    a = features.decouper_patients(patients, 0.3, 3, seed=42)
    b = features.decouper_patients(patients.sample(frac=1, random_state=1), 0.3, 3, seed=42)
    # même résultat quel que soit l'ordre des lignes en entrée
    pd.testing.assert_frame_equal(a.set_index("patient_id").sort_index(), b.set_index("patient_id").sort_index())
    assert a.patient_id.is_unique
    test = a[a.split == "test"]
    assert 10 <= len(test) <= 14 and (test.fold == -1).all()
    train = a[a.split == "train"]
    assert set(train.fold) == {0, 1, 2}
    # chaque classe de volume est présente en test quand elle a au moins 2 patients
    for classe, g in a.groupby("classe"):
        if len(g) >= 2:
            assert (g.split == "test").any()


def test_sous_echantillonnage_garde_toutes_les_lesions(spark):
    lignes = [(i, 1 if i < 100 else 0) for i in range(5000)]
    df = spark.createDataFrame(lignes, "id int, label int")
    eq, fraction = features.sous_echantillonner(df, ratio=3.0, seed=1)
    comptes = {r["label"]: r["count"] for r in eq.groupBy("label").count().collect()}
    assert comptes[1] == 100
    assert fraction == pytest.approx(300 / 4900)
    assert 200 < comptes[0] < 400


def test_features_en_cache_meme_resultat_et_fenetres_calculees_une_fois(spark):
    voxels, patients = _patient_symetrique(spark)
    voxels = voxels.withColumn("intensite", F.col("int_norm") + 10).drop("int_norm")
    cle = ["patient_id", "x", "y", "z"]
    sans = features.construire_features(voxels, patients).toPandas().sort_values(cle).reset_index(drop=True)
    assert features.compter_operateurs(features.plan_physique(features.construire_features(voxels, patients)))[
        "window"] == 6                                     # 3 fenêtres dans chaque branche de la symétrie
    cache = spark._jsparkSession.sharedState().cacheManager()
    with features.features_en_cache(voxels, patients) as df:
        plan = features.plan_physique(df)
        avec = df.toPandas().sort_values(cle).reset_index(drop=True)
        assert not cache.isEmpty()
    assert "InMemoryRelation" in plan and features.compter_operateurs(plan)["window"] == 0   # hors sous-plan en cache
    pd.testing.assert_frame_equal(sans, avec)
    assert cache.isEmpty()                                 # cache libéré à la sortie du bloc
