"""Segmentation d'un patient de test sans Spark, pour la page « Segmentation » du tableau de bord.

Le pipeline sauvegardé (models/meilleur_modele) est relu directement depuis ses fichiers Parquet :
- Ecreteur : bornes et colonnes lues dans ses métadonnées ;
- StandardScaler : moyenne et écart-type lus dans ses données ;
- RandomForest : les 100 arbres (nœuds, seuils, comptes par classe) lus dans ses données.
La prédiction refait le calcul de Spark avec numpy : un bloc va à gauche si feature <= seuil, et la
probabilité de lésion est la moyenne, sur les arbres, de la part de lésion dans la feuille atteinte.
Les features du patient sont celles calculées par l'étape 5 (data/features/test) : rien n'est recalculé.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _lire_metadonnees(dossier: Path) -> dict:
    return json.loads(next((dossier / "metadata").glob("part-*")).read_text(encoding="utf-8"))


def _lire_donnees(dossier: Path) -> pd.DataFrame:
    return pq.read_table(next((dossier / "data").glob("part-*.parquet"))).to_pandas()


@dataclass
class Arbre:
    feature: np.ndarray     # indice de la feature testée (-1 pour une feuille)
    seuil: np.ndarray
    gauche: np.ndarray
    droite: np.ndarray
    p_lesion: np.ndarray    # part de lésion dans le nœud (utilisée aux feuilles)


class ModeleLocal:
    """Le pipeline Ecreteur -> VectorAssembler -> StandardScaler -> RandomForest, appliqué avec numpy."""

    def __init__(self, dossier_modele: Path):
        etapes = {d.name.split("_", 2)[1]: d for d in (dossier_modele / "stages").iterdir()}
        ecreteur = _lire_metadonnees(etapes["Ecreteur"])["paramMap"]
        self.borne = float(ecreteur["borne"])
        self.a_ecreter = list(ecreteur["inputCols"])
        self.colonnes = list(_lire_metadonnees(etapes["VectorAssembler"])["paramMap"]["inputCols"])

        scaler = _lire_donnees(etapes["StandardScaler"]).iloc[0]
        params = _lire_metadonnees(etapes["StandardScaler"])["paramMap"]
        self.moyenne = np.asarray(scaler["mean"]["values"]) if params.get("withMean") else np.zeros(len(self.colonnes))
        ecart = np.asarray(scaler["std"]["values"]) if params.get("withStd", True) else np.ones(len(self.colonnes))
        self.facteur = np.where(ecart != 0, 1.0 / np.where(ecart != 0, ecart, 1.0), 0.0)

        noeuds = _lire_donnees(etapes["RandomForestClassifier"])
        self.arbres = [self._arbre(groupe) for _, groupe in noeuds.groupby("treeID", sort=True)]

    @staticmethod
    def _arbre(groupe: pd.DataFrame) -> Arbre:
        d = pd.json_normalize(groupe["nodeData"].tolist()).sort_values("id")
        assert (d["id"].to_numpy() == np.arange(len(d))).all(), "identifiants de nœuds non contigus"
        stats = np.stack(d["impurityStats"].to_numpy())
        feuille = d["leftChild"].to_numpy() < 0
        return Arbre(feature=np.where(feuille, -1, d["split.featureIndex"].to_numpy()),
                     seuil=np.array([s[0] if len(s) else 0.0 for s in d["split.leftCategoriesOrThreshold"]]),
                     gauche=d["leftChild"].to_numpy(), droite=d["rightChild"].to_numpy(),
                     p_lesion=stats[:, 1] / np.maximum(stats.sum(axis=1), 1e-12))

    def matrice(self, features: pd.DataFrame) -> np.ndarray:
        df = features[self.colonnes].copy()
        for c in self.a_ecreter:   # Ecreteur : borne puis conversion en float, comme dans Spark
            df[c] = df[c].clip(-self.borne, self.borne).astype("float32")
        return (df.to_numpy(dtype="float64") - self.moyenne) * self.facteur

    def probabilite(self, features: pd.DataFrame) -> np.ndarray:
        x = self.matrice(features)
        lignes = np.arange(len(x))
        total = np.zeros(len(x))
        for a in self.arbres:
            noeud = np.zeros(len(x), dtype=np.int64)
            while True:
                actifs = a.feature[noeud] >= 0
                if not actifs.any():
                    break
                n = noeud[actifs]
                va_gauche = x[lignes[actifs], a.feature[n]] <= a.seuil[n]
                noeud[actifs] = np.where(va_gauche, a.gauche[n], a.droite[n])
            total += a.p_lesion[noeud]
        return total / len(self.arbres)


# --- Image : coupe axiale avec la lésion réelle et la lésion prédite ----------------------------------
def lire_features(features_dir: Path, patient_id: str) -> pd.DataFrame:
    fichiers = sorted((features_dir / f"patient_id={patient_id}").glob("*.parquet"))
    return pd.concat([pq.read_table(f).to_pandas() for f in fichiers], ignore_index=True)


def axe_haut_bas(affine) -> tuple[int, int]:
    """Axe du tableau qui va de bas en haut (S), et son sens (+1 si l'indice croît vers le haut)."""
    ornt = nib.orientations.io_orientation(affine)
    axe = int(np.where(ornt[:, 0] == 2)[0][0])
    return axe, int(ornt[axe, 1])


def _plan_axial(tranche: np.ndarray, affine, axe_is: int) -> np.ndarray:
    """Remet une coupe 2D dans l'ordre (gauche-droite, arrière-avant), indices croissants vers R et A."""
    ornt = nib.orientations.io_orientation(affine)
    autres = [i for i in range(3) if i != axe_is]
    if ornt[autres[0], 0] != 0:            # le premier axe restant n'est pas gauche-droite : on échange
        tranche, autres = tranche.T, autres[::-1]
    for k, axe in enumerate(autres):
        if ornt[axe, 1] < 0:
            tranche = np.flip(tranche, axis=k)
    return tranche


def coupe(atlas_dir: Path, t1_rel: str, masque_rel: str, blocs: pd.DataFrame, taille_bloc: tuple[int, int, int],
          indice: int) -> dict:
    """Coupe axiale n° indice (comptée de bas en haut) : IRM, lésion réelle (voxels) et prédite (blocs)."""
    t1 = nib.load(str(atlas_dir / t1_rel))
    masque = nib.load(str(atlas_dir / masque_rel))
    axe, sens = axe_haut_bas(t1.affine)
    n = t1.shape[axe]
    i = indice if sens > 0 else n - 1 - indice
    tranche = [slice(None)] * 3
    tranche[axe] = i
    image = np.asarray(t1.dataobj[tuple(tranche)], dtype="float32")
    reel = np.asarray(masque.dataobj[tuple(tranche)]) > 0

    # blocs prédits lésion dans cette couche de blocs, agrandis à la taille des voxels
    coords = ["x", "y", "z"]
    autres = [k for k in range(3) if k != axe]
    couche = blocs[blocs[coords[axe]] == i // taille_bloc[axe]]
    grille = np.zeros([-(-t1.shape[k] // taille_bloc[k]) for k in autres], dtype=bool)
    grille[couche[coords[autres[0]]].to_numpy(), couche[coords[autres[1]]].to_numpy()] = True
    predit = np.repeat(np.repeat(grille, taille_bloc[autres[0]], axis=0), taille_bloc[autres[1]], axis=1)
    predit = predit[:t1.shape[autres[0]], :t1.shape[autres[1]]]
    return {"image": _plan_axial(image, t1.affine, axe), "reel": _plan_axial(reel, t1.affine, axe),
            "predit": _plan_axial(predit, t1.affine, axe), "n_coupes": n, "zoom": t1.header.get_zooms()[:3]}
