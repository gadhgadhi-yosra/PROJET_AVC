"""Étape 3 : ingestion des IRM NIfTI en table de voxels Parquet.

Chaque patient est lu par un worker (mapInPandas, API Pandas de Spark) avec nibabel.
Le volume est ramené sur une grille d'environ TAILLE_BLOC_MM par agrégation par blocs :
- intensite     = moyenne des voxels du bloc
- frac_cerveau  = proportion de voxels non nuls (l'image fournie est déjà sans crâne)
- frac_lesion   = proportion de voxels de lésion
- label         = 1 si frac_lesion >= SEUIL_LESION
Les blocs hors cerveau sont retirés, sauf s'ils contiennent de la lésion.
La table est écrite en Parquet partitionné par patient_id.

Usage : python -m src.ingestion [--limite 3]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Callable, Iterator

import nibabel as nib
import numpy as np
import pandas as pd

from src import config
from src.donnees import lire_manifeste

log = config.get_logger("ingestion")

SCHEMA_VOXELS = ("patient_id string, x int, y int, z int, intensite float, "
                 "frac_cerveau float, frac_lesion float, label int")
SCHEMA_CONTROLE = ("patient_id string, bloc_x int, bloc_y int, bloc_z int, vol_voxel_mm3 double, "
                   "voxels_par_bloc int, n_lesion_natif long, n_cerveau_natif long, axcodes string")


def taille_bloc(zooms, cible_mm: float = config.TAILLE_BLOC_MM) -> tuple[int, int, int]:
    """Nombre de voxels par axe pour obtenir un bloc d'environ cible_mm."""
    return tuple(max(1, round(cible_mm / float(z))) for z in zooms[:3])


def _blocs(tranche: np.ndarray, bloc, n_blocs) -> np.ndarray:
    """Moyenne par blocs d'une tranche (X, Y, bz), complétée par des zéros si besoin."""
    bx, by, bz = bloc
    nx, ny = n_blocs
    pad = [(0, nx * bx - tranche.shape[0]), (0, ny * by - tranche.shape[1]), (0, bz - tranche.shape[2])]
    t = np.pad(tranche, pad)
    return t.reshape(nx, bx, ny, by, bz).mean(axis=(1, 3, 4), dtype=np.float64)


def agreger_volume(lire_tranche: Callable[[int, int], tuple[np.ndarray, np.ndarray]],
                   forme, bloc, seuil_lesion: float = config.SEUIL_LESION,
                   seuil_cerveau: float = config.SEUIL_CERVEAU) -> pd.DataFrame:
    """Agrège un volume tranche par tranche le long de z pour limiter la mémoire.

    lire_tranche(z0, z1) renvoie (t1, masque) pour les coupes z0..z1-1.
    """
    bx, by, bz = bloc
    nx, ny, nz = (math.ceil(forme[i] / bloc[i]) for i in range(3))
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    morceaux = []
    for k in range(nz):
        t1, masque = lire_tranche(k * bz, min((k + 1) * bz, forme[2]))
        t1 = np.asarray(t1, dtype=np.float32)
        intensite = _blocs(t1, bloc, (nx, ny))
        frac_cerveau = _blocs((t1 > 0).astype(np.float32), bloc, (nx, ny))
        frac_lesion = _blocs((np.asarray(masque) > 0).astype(np.float32), bloc, (nx, ny))
        garde = (frac_cerveau >= seuil_cerveau) | (frac_lesion > 0)
        if not garde.any():
            continue
        morceaux.append(pd.DataFrame({
            "x": ix[garde].astype(np.int32),
            "y": iy[garde].astype(np.int32),
            "z": np.full(int(garde.sum()), k, np.int32),
            "intensite": intensite[garde].astype(np.float32),
            "frac_cerveau": frac_cerveau[garde].astype(np.float32),
            "frac_lesion": frac_lesion[garde].astype(np.float32),
        }))
    colonnes = ["x", "y", "z", "intensite", "frac_cerveau", "frac_lesion"]
    df = pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame(columns=colonnes)
    # petite tolérance : les proportions sont calculées en flottant
    df["label"] = (df["frac_lesion"] >= seuil_lesion - 1e-6).astype(np.int32)
    return df


def lire_patient(t1_path: str, masque_path: str) -> pd.DataFrame:
    """Lit un patient avec nibabel et renvoie ses blocs agrégés."""
    # keep_file_open : le gzip reste ouvert, la lecture des tranches successives ne repart pas du début
    t1 = nib.load(t1_path, keep_file_open=True)
    masque = nib.load(masque_path, keep_file_open=True)
    bloc = taille_bloc(t1.header.get_zooms())

    def lire_tranche(z0, z1):
        return t1.dataobj[:, :, z0:z1], masque.dataobj[:, :, z0:z1]

    return agreger_volume(lire_tranche, t1.shape, bloc)


def _udf_voxels(lots: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """Fonction exécutée par les workers : un lot = un ou plusieurs patients du manifeste."""
    for lot in lots:
        for p in lot.itertuples():
            df = lire_patient(p.t1_path, p.masque_path)
            df.insert(0, "patient_id", p.patient_id)
            yield df
            del df   # libère le patient avant de lire le suivant


def _udf_controle(lots: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """Compte les voxels de lésion et de cerveau dans le volume d'origine (référence du contrôle)."""
    for lot in lots:
        lignes = []
        for p in lot.itertuples():
            t1 = nib.load(p.t1_path, keep_file_open=True)
            zooms = t1.header.get_zooms()[:3]
            bloc = taille_bloc(zooms)
            n_lesion = int(np.count_nonzero(np.asarray(nib.load(p.masque_path).dataobj) > 0))
            # comptage par tranches de 32 coupes : les volumes SOOP font près de 800 Mo en mémoire
            n_cerveau = sum(int(np.count_nonzero(t1.dataobj[:, :, z:z + 32] > 0))
                            for z in range(0, t1.shape[2], 32))
            axcodes = "".join(nib.aff2axcodes(t1.affine))   # ex. "LAS" : orientation des axes de la grille
            lignes.append((p.patient_id, *bloc, float(np.prod(zooms)), int(np.prod(bloc)), n_lesion, n_cerveau,
                           axcodes))
        yield pd.DataFrame(lignes, columns=[c.split()[0] for c in SCHEMA_CONTROLE.split(", ")])


def manifeste_spark(spark, patients: list[dict], atlas_dir: Path,
                    parallelisme: int = config.PARALLELISME_NIFTI):
    """DataFrame du manifeste découpé en `parallelisme` partitions.

    Le nombre de partitions borne le nombre de workers qui lisent des NIfTI en même temps
    (avec 8 lectures simultanées, la machine de test manquait de RAM). Les patients sont
    distribués en alternance pour ne pas regrouper les gros volumes d'un même centre.
    """
    lignes = [(p["patient_id"], str(atlas_dir / p["t1_rel"]), str(atlas_dir / p["masque_rel"])) for p in patients]
    n = max(1, min(parallelisme, len(lignes)))
    groupes = [lignes[k::n] for k in range(n)]   # la partition k reçoit lignes[k::n]
    rdd = spark.sparkContext.parallelize(range(n), numSlices=n).flatMap(lambda k: groupes[k])
    return spark.createDataFrame(rdd, "patient_id string, t1_path string, masque_path string")


def ingerer(spark, patients: list[dict], atlas_dir: Path = config.ATLAS_DIR,
            sortie: Path = config.VOXELS_DIR) -> None:
    """Lit les NIfTI en parallèle et écrit la table de voxels partitionnée par patient."""
    manifeste = manifeste_spark(spark, patients, atlas_dir)
    voxels = manifeste.mapInPandas(_udf_voxels, SCHEMA_VOXELS)
    (voxels.write.mode("overwrite")
        .partitionBy("patient_id")
        .parquet(str(sortie)))


def controler_lesions(spark, patients: list[dict], atlas_dir: Path = config.ATLAS_DIR,
                      voxels_dir: Path = config.VOXELS_DIR) -> pd.DataFrame:
    """Compare, par patient, la lésion d'origine et la lésion après agrégation.

    - lesion_reconstituee = somme(frac_lesion) x voxels_par_bloc : doit retrouver exactement
      le nombre de voxels de lésion d'origine (aucune perte par le filtrage)
    - n_blocs_label1 : nombre de blocs étiquetés lésion ; 0 alors que la lésion existe = lésion disparue
    """
    natif = manifeste_spark(spark, patients, atlas_dir).mapInPandas(_udf_controle, SCHEMA_CONTROLE)
    natif.createOrReplaceTempView("natif")
    spark.read.parquet(str(voxels_dir)).createOrReplaceTempView("voxels")
    resultat = spark.sql("""
        WITH agrege AS (
            SELECT patient_id,
                   COUNT(*)                                   AS n_blocs,
                   SUM(label)                                 AS n_blocs_label1,
                   SUM(CASE WHEN frac_lesion > 0 THEN 1 END)  AS n_blocs_touches,
                   SUM(frac_lesion)                           AS somme_frac
            FROM voxels GROUP BY patient_id
        )
        SELECT n.patient_id, n.axcodes, n.bloc_x, n.bloc_y, n.bloc_z,
               n.n_cerveau_natif, a.n_blocs,
               n.n_lesion_natif,
               CAST(ROUND(a.somme_frac * n.voxels_par_bloc) AS LONG)         AS lesion_reconstituee,
               COALESCE(a.n_blocs_touches, 0)                                 AS n_blocs_touches,
               COALESCE(a.n_blocs_label1, 0)                                  AS n_blocs_label1,
               ROUND(n.voxels_par_bloc * n.vol_voxel_mm3, 4)                  AS vol_bloc_mm3,
               ROUND(n.n_lesion_natif * n.vol_voxel_mm3 / 1000, 2)            AS vol_lesion_avant_ml,
               ROUND(COALESCE(a.n_blocs_label1, 0) * n.voxels_par_bloc * n.vol_voxel_mm3 / 1000, 2)
                                                                              AS vol_lesion_apres_ml
        FROM natif n LEFT JOIN agrege a ON n.patient_id = a.patient_id
        ORDER BY n.patient_id
    """).toPandas()   # une ligne par patient : petit résultat
    ecart = (resultat["lesion_reconstituee"] - resultat["n_lesion_natif"]).abs()
    resultat["statut"] = np.select(
        [resultat["n_lesion_natif"] == 0, ecart > 0, resultat["n_blocs_label1"] == 0],
        ["sans lésion", "PERTE", "DISPARUE au seuil"], default="ok")
    return resultat


def orientation(axcodes: str) -> dict:
    """Indice de l'axe de grille pour chaque direction anatomique, et sens (+1 vers A ou S).

    "LAS" -> gauche-droite sur l'axe 0, antéro-postérieur sur l'axe 1 (vers A), inféro-supérieur
    sur l'axe 2 (vers S).
    """
    paires = {"lr": "LR", "ap": "PA", "is": "IS"}   # 2e lettre = sens positif
    res = {}
    for nom, lettres in paires.items():
        axe = next(i for i, c in enumerate(axcodes) if c in lettres)
        res[f"axe_{nom}"] = axe
        res[f"sens_{nom}"] = 1 if axcodes[axe] == lettres[1] else -1
    return res


def ecrire_table_patients(spark, patients: list[dict], controle: pd.DataFrame,
                          sortie: Path = config.PATIENTS_DIR) -> None:
    """Table statique des infos patients (centre, délai, orientation, taille des blocs, volume de lésion)."""
    infos = pd.DataFrame(patients)[["patient_id", "site", "jours_post_avc"]]
    infos["jours_post_avc"] = pd.to_numeric(infos["jours_post_avc"], errors="coerce")
    colonnes = ["patient_id", "axcodes", "bloc_x", "bloc_y", "bloc_z", "vol_bloc_mm3", "n_lesion_natif",
                "vol_lesion_avant_ml"]
    table = infos.merge(controle[colonnes], on="patient_id").rename(columns={"vol_lesion_avant_ml": "vol_lesion_ml"})
    table = pd.concat([table, pd.DataFrame([orientation(a) for a in table["axcodes"]])], axis=1)
    spark.createDataFrame(table).coalesce(1).write.mode("overwrite").parquet(str(sortie))
    log.info("Table patients écrite (%d lignes) : %s", len(table), sortie)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion des IRM en table de voxels Parquet")
    parser.add_argument("--limite", type=int, default=None, help="ne traiter que les N premiers patients")
    parser.add_argument("--controle-seul", action="store_true", help="refaire seulement le contrôle des lésions")
    args = parser.parse_args()

    patients = lire_manifeste()
    if args.limite:
        patients = patients[:args.limite]
    log.info("Ingestion de %d patients (bloc %.1f mm, seuil lésion %.2f, seuil cerveau %.2f)",
             len(patients), config.TAILLE_BLOC_MM, config.SEUIL_LESION, config.SEUIL_CERVEAU)

    spark = config.get_spark()
    if not args.controle_seul:
        debut = time.perf_counter()
        ingerer(spark, patients)
        log.info("Table de voxels écrite en %.1f s : %s", time.perf_counter() - debut, config.VOXELS_DIR)

    voxels = spark.read.parquet(str(config.VOXELS_DIR))
    log.info("%d blocs au total, %d patients", voxels.count(), voxels.select("patient_id").distinct().count())

    controle = controler_lesions(spark, patients)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    chemin = config.REPORTS_DIR / "controle_lesions_ingestion.csv"
    controle.to_csv(chemin, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log.info("Contrôle des lésions avant / après agrégation :\n%s", controle.to_string(index=False))
    log.info("Contrôle écrit : %s", chemin)
    ecrire_table_patients(spark, patients, controle)

    pertes = controle[controle["statut"] == "PERTE"]
    disparues = controle[controle["statut"] == "DISPARUE au seuil"]
    if len(pertes):
        raise RuntimeError(f"Voxels de lésion perdus pendant l'agrégation : {list(pertes.patient_id)}")
    if len(disparues):
        log.warning("Lésion sans aucun bloc label=1 au seuil %.2f : %s",
                    config.SEUIL_LESION, list(disparues.patient_id))
    else:
        log.info("Aucune lésion perdue ni disparue")
    config.stop_spark()


if __name__ == "__main__":
    config.lancer(main)
