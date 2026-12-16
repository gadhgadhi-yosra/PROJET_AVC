"""Étape 8 : Structured Streaming.

Deux requêtes dans la même session :

1. « segmentation » : source fichiers JSON (data/incoming, une IRM par fichier) ; pour chaque
   micro-lot (foreachBatch) : lecture des NIfTI et agrégation en blocs (même code que l'ingestion),
   features (même code que l'étape 5, voisinage en cache), segmentation avec le modèle sauvegardé
   et son seuil, volume prédit, Dice contre le masque, alerte si grosse lésion. Résultat écrit
   dans data/streaming/segmentations, un fichier Parquet par lot (lot_<batchId>.parquet).
2. « agregats » : source Parquet sur ces résultats, jointure stream-statique avec la table
   des infos patients (tous les sujets ATLAS), watermark sur l'heure d'acquisition et agrégation
   par fenêtre de temps. Les lignes trop en retard sont écartées par le watermark.

Chaque requête a son checkpoint. Les écritures sont idempotentes : un lot rejoué après une
reprise sur checkpoint (même batchId) remplace son propre fichier au lieu d'ajouter des lignes
en double. Le simulateur tourne dans un thread. Le script s'arrête quand toutes les IRM
envoyées ont été traitées (ou après --delai-max secondes).

Usage : python -m src.streaming [--n 6] [--intervalle 8] [--delai-max 1800]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src import config, monitoring, simulateur
from src.donnees import decouvrir_patients
from src.features import features_en_cache
from src.ingestion import SCHEMA_VOXELS, _udf_voxels, manifeste_spark, orientation, taille_bloc
from src.modelisation import MODELE_DIR, avec_probabilite

log = config.get_logger("streaming")

SCHEMA_IRM = "patient_id string, site string, t1_rel string, masque_rel string, horodatage timestamp"
SCHEMA_RESULTAT = ("patient_id string, horodatage timestamp, lot long, n_blocs long, n_blocs_lesion_reel long, "
                   "n_blocs_lesion_predit long, vrais_positifs long, vol_lesion_reel_ml double, "
                   "vol_lesion_predit_ml double, dice double, alerte boolean, duree_s double")
VOXELS_STREAMING_DIR = config.STREAMING_DIR / "voxels"
PROVISOIRE_STREAMING_DIR = config.STREAMING_DIR / "_provisoire"   # hors des dossiers lus par les requêtes


def fichier_lot(dossier: Path, lot_id: int) -> Path:
    """Nom fixe du fichier d'un micro-lot : le même batchId donne toujours le même fichier."""
    return dossier / f"lot_{lot_id:06d}.parquet"


def ecrire_lot(df: DataFrame, dossier: Path, lot_id: int) -> Path | None:
    """Écrit un micro-lot dans un seul fichier lot_<batchId>.parquet, remplacé s'il existe.

    Spark écrit d'abord dans un dossier provisoire, hors du dossier lu par la requête suivante,
    puis le fichier est mis en place d'un coup (os.replace). Un lot rejoué remplace donc son
    fichier : rien en double, et la source fichiers, qui retient les chemins déjà lus, ne le
    relit pas. Renvoie None si Spark n'a écrit aucun fichier (lot vide).
    """
    provisoire = PROVISOIRE_STREAMING_DIR / f"{dossier.name}_lot_{lot_id:06d}"
    df.coalesce(1).write.mode("overwrite").parquet(str(provisoire))
    morceaux = sorted(provisoire.glob("part-*.parquet"))
    cible = None
    if morceaux:
        dossier.mkdir(parents=True, exist_ok=True)
        cible = fichier_lot(dossier, lot_id)
        os.replace(morceaux[0], cible)
    shutil.rmtree(provisoire, ignore_errors=True)
    return cible


def infos_entete(irm: dict, atlas_dir: Path = config.ATLAS_DIR) -> dict:
    """Orientation et taille des blocs à partir de l'en-tête NIfTI seul (pas de lecture du volume)."""
    img = nib.load(str(atlas_dir / irm["t1_rel"]))
    zooms = img.header.get_zooms()[:3]
    bloc = taille_bloc(zooms)
    return {"patient_id": irm["patient_id"], "vol_bloc_mm3": float(np.prod(zooms)) * int(np.prod(bloc)),
            **orientation("".join(nib.aff2axcodes(img.affine)))}


def bilan_segmentation(predictions: DataFrame) -> DataFrame:
    """Une ligne par patient : blocs réels et prédits, vrais positifs, Dice (1 si les deux sont vides)."""
    pred = F.col("prediction_seuil")
    agg = (predictions.groupBy("patient_id", "vol_bloc_mm3")
           .agg(F.count("*").alias("n_blocs"),
                F.sum("label").alias("n_blocs_lesion_reel"),
                F.sum(pred).alias("n_blocs_lesion_predit"),
                F.sum(F.col("label") * pred).alias("vrais_positifs")))
    denom = F.col("n_blocs_lesion_reel") + F.col("n_blocs_lesion_predit")
    return (agg.withColumn("dice", F.when(denom > 0, 2 * F.col("vrais_positifs") / denom).otherwise(F.lit(1.0)))
               .withColumn("vol_lesion_reel_ml", F.col("n_blocs_lesion_reel") * F.col("vol_bloc_mm3") / 1000)
               .withColumn("vol_lesion_predit_ml", F.col("n_blocs_lesion_predit") * F.col("vol_bloc_mm3") / 1000))


class Segmenteur:
    """Traitement d'un micro-lot de la requête « segmentation » (appelé par foreachBatch)."""

    def __init__(self, spark, modele: PipelineModel, seuil: float, atlas_dir: Path = config.ATLAS_DIR,
                 sortie: Path = config.RESULTATS_STREAMING_DIR, voxels_dir: Path = VOXELS_STREAMING_DIR):
        self.spark = spark
        self.modele = modele
        self.seuil = seuil
        self.atlas_dir = atlas_dir
        self.sortie = sortie
        self.voxels_dir = voxels_dir
        self.n_traitees = 0

    def __call__(self, lot: DataFrame, lot_id: int) -> None:
        debut = time.perf_counter()
        if fichier_lot(self.sortie, lot_id).exists():
            # lot rejoué après une reprise sur checkpoint : son résultat est déjà écrit en entier
            n = lot.count()
            log.info("Lot %d déjà écrit (%d IRM) : rejoué sans rien refaire", lot_id, n)
            self.n_traitees += n
            return
        # quelques lignes de métadonnées, pas des voxels. L'heure passe en secondes epoch : collect()
        # rendrait une heure locale naïve, relue ensuite comme UTC (fuseau de la session) -> décalage
        irms = [r.asDict() for r in lot.withColumn("t_epoch", F.col("horodatage").cast("double"))
                                       .drop("horodatage").collect()]
        if not irms:
            return
        ids = [i["patient_id"] for i in irms]
        log.info("Lot %d : %d IRM reçue(s) : %s", lot_id, len(irms), ", ".join(ids))

        # 1. blocs de voxels, écrits sur disque pour ne lire chaque NIfTI qu'une fois ;
        #    un dossier par lot, écrasé : un lot rejoué n'ajoute pas de blocs en double
        manifeste = manifeste_spark(self.spark, irms, self.atlas_dir)
        voxels_lot = self.voxels_dir / f"lot_{lot_id:06d}"
        (manifeste.mapInPandas(_udf_voxels, SCHEMA_VOXELS)
            .write.mode("overwrite").partitionBy("patient_id").parquet(str(voxels_lot)))
        voxels = self.spark.read.parquet(str(voxels_lot))

        # 2. features (même code qu'en batch, voisinage en cache) puis segmentation
        entetes = self.spark.createDataFrame(pd.DataFrame([infos_entete(i, self.atlas_dir) for i in irms]))
        with features_en_cache(voxels, entetes) as features:
            predictions = (avec_probabilite(self.modele.transform(features))
                           .withColumn("prediction_seuil", (F.col("p_lesion") >= self.seuil).cast("int"))
                           .join(F.broadcast(entetes.select("patient_id", "vol_bloc_mm3")), "patient_id"))
            bilan = bilan_segmentation(predictions).toPandas()   # une ligne par IRM

        # 3. résultats et alertes
        heures = {i["patient_id"]: pd.Timestamp(i["t_epoch"], unit="s") for i in irms}   # UTC naïf
        bilan["horodatage"] = bilan["patient_id"].map(heures)
        bilan["lot"] = lot_id
        bilan["duree_s"] = round(time.perf_counter() - debut, 1)
        sites = {i["patient_id"]: i["site"] for i in irms}
        bilan["alerte"] = [monitoring.alerter(r.patient_id, r.vol_lesion_predit_ml, r.horodatage, sites[r.patient_id])
                           for r in bilan.itertuples()]
        colonnes = [c.split()[0] for c in SCHEMA_RESULTAT.split(", ")]
        ecrire_lot(self.spark.createDataFrame(bilan[colonnes], SCHEMA_RESULTAT), self.sortie, lot_id)
        self.n_traitees += len(irms)
        for r in bilan.itertuples():
            log.info("  %s : %.1f mL prédits / %.1f mL réels, Dice %.3f", r.patient_id,
                     r.vol_lesion_predit_ml, r.vol_lesion_reel_ml, r.dice)
        log.info("Lot %d traité en %.1f s", lot_id, time.perf_counter() - debut)


def ecrire_infos_patients(spark, sortie: Path = config.INFOS_PATIENTS_DIR) -> DataFrame:
    """Table statique : tous les sujets ATLAS (centre, délai depuis l'AVC). Sert à la jointure stream-statique."""
    if not sortie.exists():
        sujets = pd.DataFrame([{"patient_id": p.patient_id, "site": p.site, "jours_post_avc": p.jours_post_avc}
                               for p in decouvrir_patients(config.ATLAS_DIR)])
        sujets["jours_post_avc"] = pd.to_numeric(sujets["jours_post_avc"], errors="coerce")
        spark.createDataFrame(sujets).coalesce(1).write.mode("overwrite").parquet(str(sortie))
        log.info("Table des infos patients écrite : %d sujets", len(sujets))
    return spark.read.parquet(str(sortie))


def ecrire_agregats(lot: DataFrame, lot_id: int, sortie: Path = config.AGREGATS_STREAMING_DIR) -> None:
    """foreachBatch de la requête « agregats » : un fichier par lot, remplacé si le lot est rejoué."""
    ecrire_lot(lot.select(F.col("fenetre.start").alias("debut"), F.col("fenetre.end").alias("fin"), "*")
                  .drop("fenetre").withColumn("lot", F.lit(lot_id)), sortie, lot_id)


def requete_agregats(spark, infos: DataFrame):
    """Stream-statique + watermark + fenêtre de temps, en mode update."""
    resultats = (spark.readStream.schema(SCHEMA_RESULTAT)
                 .parquet(str(config.RESULTATS_STREAMING_DIR)))
    enrichi = resultats.join(F.broadcast(infos), "patient_id", "left")
    agregats = (enrichi.withWatermark("horodatage", config.WATERMARK_STREAMING)
                .groupBy(F.window("horodatage", config.FENETRE_STREAMING).alias("fenetre"))
                .agg(F.count("*").alias("n_irm"),
                     F.approx_count_distinct("site").alias("n_centres"),
                     F.round(F.avg("vol_lesion_predit_ml"), 2).alias("vol_predit_moyen_ml"),
                     F.round(F.max("vol_lesion_predit_ml"), 2).alias("vol_predit_max_ml"),
                     F.sum(F.col("alerte").cast("int")).alias("n_alertes"),
                     F.round(F.avg("dice"), 3).alias("dice_moyen"),
                     F.round(F.avg("jours_post_avc"), 0).alias("jours_post_avc_moyen")))

    return (agregats.writeStream.queryName("agregats").outputMode("update")
            .foreachBatch(ecrire_agregats)
            .option("checkpointLocation", str(config.CHECKPOINT_DIR / "agregats"))
            .trigger(processingTime=config.DECLENCHEMENT_STREAMING)
            .start())


def reinitialiser() -> None:
    """Repart d'un état vide : dossier surveillé, sorties et checkpoints (rien des données d'origine)."""
    for d in (config.INCOMING_DIR, config.STREAMING_DIR):
        if d.exists():
            shutil.rmtree(d)
    for f in (config.PROGRESSION_PATH, config.ALERTES_PATH):
        f.unlink(missing_ok=True)
    config.INCOMING_DIR.mkdir(parents=True)
    config.RESULTATS_STREAMING_DIR.mkdir(parents=True)


def etat_final(spark) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Résultats par IRM et dernier état de chaque fenêtre (le mode update réécrit une fenêtre à chaque lot)."""
    res = spark.read.parquet(str(config.RESULTATS_STREAMING_DIR)).orderBy("lot", "patient_id").toPandas()
    if config.AGREGATS_STREAMING_DIR.exists():
        agg = spark.read.parquet(str(config.AGREGATS_STREAMING_DIR)).toPandas()
        agg = agg.sort_values("lot").groupby("debut").tail(1).sort_values("debut").reset_index(drop=True)
    else:
        agg = pd.DataFrame()
    return res, agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=config.N_IRM_STREAMING)
    parser.add_argument("--intervalle", type=float, default=config.INTERVALLE_ARRIVEE_S)
    parser.add_argument("--delai-max", type=float, default=1800)
    args = parser.parse_args()

    meta = json.loads((config.MODELS_DIR / "meilleur_modele.json").read_text(encoding="utf-8"))
    seuil = float(meta["seuil"])
    irms = simulateur.choisir_irm(args.n)   # avant Spark : lecture des masques par nibabel
    log.info("IRM simulées : %s", ", ".join(f"{i['patient_id']} ({i['vol_lesion_reel_ml']} mL)" for i in irms))

    reinitialiser()
    spark = config.get_spark()
    spark.streams.addListener(monitoring.JournalProgression())
    modele = PipelineModel.load(str(MODELE_DIR))
    log.info("Modèle %s chargé, seuil %.3f (%s)", meta.get("modele"), seuil, meta.get("origine_seuil"))
    infos = ecrire_infos_patients(spark)

    segmenteur = Segmenteur(spark, modele, seuil)
    q1 = (spark.readStream.schema(SCHEMA_IRM).option("maxFilesPerTrigger", 1).json(str(config.INCOMING_DIR))
          .writeStream.queryName("segmentation").foreachBatch(segmenteur)
          .option("checkpointLocation", str(config.CHECKPOINT_DIR / "segmentation"))
          .trigger(processingTime=config.DECLENCHEMENT_STREAMING)
          .start())
    q2 = requete_agregats(spark, infos)

    arret = threading.Event()
    fil = threading.Thread(target=simulateur.simuler, args=(irms, args.intervalle), kwargs={"arret": arret},
                           daemon=True)
    fil.start()
    debut = time.time()
    try:
        while segmenteur.n_traitees < len(irms):
            if time.time() - debut > args.delai_max:
                raise TimeoutError(f"{segmenteur.n_traitees}/{len(irms)} IRM traitées après {args.delai_max:.0f} s")
            for q in (q1, q2):
                if q.exception() is not None:
                    raise RuntimeError(f"requête {q.name} en échec : {q.exception()}")
            time.sleep(2)
        q2.processAllAvailable()   # dernières lignes de résultats agrégées
    finally:
        arret.set()
        for q in (q1, q2):
            q.stop()
    time.sleep(3)   # les événements du listener arrivent de façon asynchrone
    log.info("%d IRM traitées en %.0f s", segmenteur.n_traitees, time.time() - debut)

    res, agg = etat_final(spark)
    res.to_csv(config.REPORTS_DIR / "streaming_segmentations.csv", index=False)
    agg.to_csv(config.REPORTS_DIR / "streaming_fenetres.csv", index=False)
    log.info("Fenêtres agrégées :\n%s", agg.to_string(index=False))
    monitoring.rapport_monitoring()


if __name__ == "__main__":
    config.lancer(main)
