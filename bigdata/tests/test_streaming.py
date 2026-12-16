"""Tests du simulateur, du monitoring, du bilan de segmentation et de l'écriture idempotente du streaming."""
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from src import monitoring, simulateur
from src.outils import vers_markdown


def test_horodatages_croissants_puis_un_retard():
    h = simulateur.horodatages(6, ecart_min=4)
    assert [(x - simulateur.T0) / timedelta(minutes=1) for x in h[:-1]] == [0, 4, 8, 12, 16]
    # la dernière IRM est plus ancienne que le maximum moins le watermark (5 min) : elle sera écartée
    assert max(h) - h[-1] > timedelta(minutes=5)


def test_depot_atomique(tmp_path):
    irm = {"patient_id": "sub-x", "site": "R0", "t1_rel": "a", "masque_rel": "b",
           "horodatage": "2026-01-05T08:00:00+00:00"}
    f = simulateur.deposer(irm, tmp_path / "incoming", tmp_path / "tmp")
    assert f.parent == tmp_path / "incoming"
    assert json.loads(f.read_text(encoding="utf-8")) == irm
    assert list((tmp_path / "tmp").iterdir()) == []   # rien ne reste dans le dossier provisoire


def test_alerte_seulement_au_dessus_du_seuil(tmp_path):
    chemin = tmp_path / "alertes.jsonl"
    assert not monitoring.alerter("p1", 10.0, "t", seuil_ml=50, chemin=chemin)
    assert not monitoring.alerter("p2", None, "t", seuil_ml=50, chemin=chemin)
    assert monitoring.alerter("p3", 50.0, "t", seuil_ml=50, chemin=chemin)
    lignes = [json.loads(x) for x in chemin.read_text(encoding="utf-8").splitlines()]
    assert [x["patient_id"] for x in lignes] == ["p3"]


def test_lecture_progression(tmp_path):
    chemin = tmp_path / "prog.jsonl"
    lots = [{"name": "q", "batchId": 0, "timestamp": "t0", "numInputRows": 0, "durationMs": {"triggerExecution": 10}},
            {"name": "q", "batchId": 1, "timestamp": "t1", "numInputRows": 2, "processedRowsPerSecond": 0.5,
             "durationMs": {"triggerExecution": 4000, "addBatch": 3900}, "eventTime": {"watermark": "w"},
             "stateOperators": [{"numRowsTotal": 3, "numRowsDroppedByWatermark": 1}]}]
    chemin.write_text("\n".join(json.dumps(x) for x in lots) + "\n\n", encoding="utf-8")
    prog = monitoring.lire_progression(chemin)
    assert list(prog.lignes_entree) == [0, 2]
    assert prog.iloc[1].lignes_tardives_ecartees == 1 and prog.iloc[1].lignes_etat == 3
    assert monitoring.lire_progression(tmp_path / "absent.jsonl").empty


def test_vers_markdown():
    df = pd.DataFrame({"a": ["x|y", None], "b": [1.23456, np.nan], "c": [2.0, 3.0], "d": [True, False]})
    lignes = vers_markdown(df, decimales=2).splitlines()
    assert lignes[0] == "| a | b | c | d |"
    assert lignes[2] == "| x\\|y | 1.23 | 2 | oui |"
    assert lignes[3] == "|  |  | 3 | non |"


def test_bilan_segmentation(spark):
    from src.streaming import bilan_segmentation
    lignes = [("p1", 8.0, 1, 1), ("p1", 8.0, 1, 0), ("p1", 8.0, 0, 1), ("p1", 8.0, 0, 0),
              ("p2", 8.0, 0, 0), ("p2", 8.0, 0, 0)]
    df = spark.createDataFrame(lignes, "patient_id string, vol_bloc_mm3 double, label int, prediction_seuil int")
    b = bilan_segmentation(df).toPandas().set_index("patient_id")
    assert b.loc["p1", "dice"] == 0.5                       # 2*1 / (2+2)
    assert b.loc["p1", "vol_lesion_reel_ml"] == 2 * 8.0 / 1000
    assert b.loc["p2", "dice"] == 1.0                       # rien à trouver, rien de prédit


def test_memes_resultats_tolere_l_ordre_de_sommation():
    from src.avance import memes_resultats
    assert memes_resultats([("a", 1, 0.1 + 0.2)], [("a", 1, 0.3)])
    assert not memes_resultats([("a", 1, 0.31)], [("a", 1, 0.3)])
    assert not memes_resultats([("a", 1, 0.3)], [("b", 1, 0.3)])
    assert not memes_resultats([("a", 1)], [("a", 1), ("b", 2)])


def test_compter_operateurs_plan_final_aqe_seulement():
    from src.features import compter_operateurs
    plan = ("== Physical Plan ==\nAdaptiveSparkPlan (9)\n+- == Final Plan ==\n   ResultQueryStage (4)\n"
            "   +- * HashAggregate (3)\n      +- ShuffleQueryStage (2)\n         +- Exchange (1)\n"
            "+- == Initial Plan ==\n   HashAggregate (8)\n   +- Exchange (7)\n      +- SortMergeJoin (6)\n\n(1) Exchange\n")
    c = compter_operateurs(plan)
    assert c["exchange"] == 1 and c["hash_aggregate"] == 1 and c["sort_merge_join"] == 0


def test_alerte_pas_de_doublon_si_lot_rejoue(tmp_path):
    chemin = tmp_path / "alertes.jsonl"
    assert monitoring.alerter("p1", 80.0, "2026-01-05 08:00:00", seuil_ml=50, chemin=chemin)
    assert monitoring.alerter("p1", 80.0, "2026-01-05 08:00:00", seuil_ml=50, chemin=chemin)   # rejoué
    assert monitoring.alerter("p1", 80.0, "2026-01-05 09:00:00", seuil_ml=50, chemin=chemin)   # autre IRM
    lignes = [json.loads(x) for x in chemin.read_text(encoding="utf-8").splitlines()]
    assert [x["horodatage_irm"] for x in lignes] == ["2026-01-05 08:00:00", "2026-01-05 09:00:00"]


def test_lot_rejoue_sur_checkpoint_n_ecrit_rien_en_double(spark, tmp_path, monkeypatch):
    """Vraie reprise : on efface le commit du lot 0 du checkpoint, Spark rejoue ce lot (même batchId)."""
    from src import streaming
    monkeypatch.setattr(streaming, "PROVISOIRE_STREAMING_DIR", tmp_path / "_provisoire")
    entree, sortie, chk = tmp_path / "entree", tmp_path / "sortie", tmp_path / "chk"
    entree.mkdir()
    (entree / "a.json").write_text('{"patient_id": "p1", "v": 1}\n{"patient_id": "p2", "v": 2}\n', encoding="utf-8")
    vus = []

    def traiter(lot, lot_id):
        vus.append(lot_id)
        streaming.ecrire_lot(lot, sortie, lot_id)

    def lancer_ecriture():
        (spark.readStream.schema("patient_id string, v long").json(str(entree))
         .writeStream.foreachBatch(traiter).option("checkpointLocation", str(chk / "ecriture"))
         .trigger(availableNow=True).start().awaitTermination())

    lus = []   # ce que voit une requête en aval qui lit la sortie comme source fichiers (requête « agregats »)

    def lancer_lecture():
        (spark.readStream.schema("patient_id string, v long").parquet(str(sortie))
         .writeStream.foreachBatch(lambda lot, _: lus.extend(r.patient_id for r in lot.collect()))
         .option("checkpointLocation", str(chk / "lecture")).trigger(availableNow=True).start().awaitTermination())

    lancer_ecriture()
    lancer_lecture()
    # panne simulée entre l'écriture du lot et son commit : le lot 0 sera rejoué au redémarrage
    for f in (chk / "ecriture" / "commits").glob("*0*"):
        f.unlink()
    lancer_ecriture()
    lancer_lecture()

    assert vus == [0, 0]                                        # le même lot a bien été rejoué
    assert [f.name for f in sortie.iterdir()] == ["lot_000000.parquet"]
    assert sorted(r.patient_id for r in spark.read.parquet(str(sortie)).collect()) == ["p1", "p2"]
    assert sorted(lus) == ["p1", "p2"]                          # l'aval n'a rien relu en double
    assert not (tmp_path / "_provisoire").exists() or not any((tmp_path / "_provisoire").iterdir())


def test_segmenteur_saute_un_lot_deja_ecrit(spark, tmp_path):
    from src.streaming import Segmenteur, fichier_lot
    tmp_path.joinpath("lot_000003.parquet").write_bytes(b"")
    seg = Segmenteur(spark, modele=None, seuil=0.5, sortie=tmp_path, voxels_dir=tmp_path / "voxels")
    lot = spark.createDataFrame([("p1",)], "patient_id string")
    seg(lot, 3)   # le modèle (None) n'est jamais utilisé : rien n'est recalculé
    assert seg.n_traitees == 1 and not (tmp_path / "voxels").exists()
    assert fichier_lot(tmp_path, 3).name == "lot_000003.parquet"
