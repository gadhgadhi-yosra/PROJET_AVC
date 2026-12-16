"""Simulateur d'arrivée d'IRM pour l'étape 8.

Dépose dans data/incoming un petit fichier JSON par IRM « reçue » : identifiant, centre,
chemins des NIfTI (relatifs à ATLAS_DIR) et heure d'acquisition (temps d'événement).
Les patients envoyés ne font pas partie des 40 patients du manifeste : le modèle ne les a jamais vus.

- l'heure d'acquisition avance de ECART_EVENEMENTS_MIN minutes à chaque IRM ;
- la dernière IRM arrive en retard (heure d'acquisition ancienne) pour montrer le watermark ;
- au moins une IRM a une lésion d'au moins SEUIL_ALERTE_ML (pour montrer l'alerte) ;
- chaque fichier est écrit dans un dossier temporaire puis renommé : le streaming ne lit
  jamais un fichier à moitié écrit.

Usage : python -m src.simulateur [--n 6] [--intervalle 8]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from src import config
from src.donnees import decouvrir_patients, lire_manifeste

log = config.get_logger("simulateur")

T0 = datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc)   # début fictif de la journée d'acquisition
MAX_VOXELS = 16_000_000   # on écarte les très gros volumes (SOOP, ~800 Mo en mémoire) pour la démo


def volume_lesion_ml(masque_path: Path) -> float:
    """Volume de lésion du masque d'origine, lu par tranches."""
    img = nib.load(str(masque_path), keep_file_open=True)
    n = sum(int(np.count_nonzero(np.asarray(img.dataobj[:, :, z:z + 32]) > 0)) for z in range(0, img.shape[2], 32))
    return n * float(np.prod(img.header.get_zooms()[:3])) / 1000


def choisir_irm(n: int = config.N_IRM_STREAMING, seed: int = config.SEED,
                seuil_ml: float = config.SEUIL_ALERTE_ML, atlas_dir: Path = config.ATLAS_DIR) -> list[dict]:
    """n patients hors manifeste, tirés au hasard (graine fixe), dont au moins un gros volume de lésion."""
    deja_vus = {p["patient_id"] for p in lire_manifeste()}
    candidats = [p for p in decouvrir_patients(atlas_dir) if p.patient_id not in deja_vus]
    random.Random(seed).shuffle(candidats)
    choisis, gros = [], None
    for p in candidats:
        img = nib.load(str(atlas_dir / p.t1_rel))
        if int(np.prod(img.shape[:3])) > MAX_VOXELS:
            continue
        vol = volume_lesion_ml(atlas_dir / p.masque_rel)
        if vol == 0:
            continue
        info = {"patient_id": p.patient_id, "site": p.site, "t1_rel": p.t1_rel, "masque_rel": p.masque_rel,
                "vol_lesion_reel_ml": round(vol, 2)}
        if vol >= seuil_ml and gros is None:
            gros = info
        elif len(choisis) < n - 1:
            choisis.append(info)
        if gros is not None and len(choisis) == n - 1:
            break
    if gros is None:
        raise RuntimeError(f"aucun patient hors manifeste avec une lésion >= {seuil_ml} mL")
    choisis.insert(1, gros)   # la grosse lésion arrive en 2e position
    return choisis[:n]


def horodatages(n: int, ecart_min: float = config.ECART_EVENEMENTS_MIN) -> list[datetime]:
    """Heures d'acquisition croissantes ; la dernière IRM est en retard (acquise juste après la première)."""
    heures = [T0 + timedelta(minutes=i * ecart_min) for i in range(n)]
    if n >= 3:
        heures[-1] = T0 + timedelta(minutes=1)
    return heures


def deposer(irm: dict, dossier: Path, tmp: Path) -> Path:
    """Écriture atomique : fichier temporaire puis renommage dans le dossier surveillé."""
    tmp.mkdir(parents=True, exist_ok=True)
    dossier.mkdir(parents=True, exist_ok=True)
    nom = f"irm_{irm['horodatage'].replace(':', '').replace('-', '')}_{irm['patient_id']}.json"
    provisoire = tmp / nom
    provisoire.write_text(json.dumps(irm, ensure_ascii=False), encoding="utf-8")
    os.replace(provisoire, dossier / nom)
    return dossier / nom


def simuler(irms: list[dict], intervalle_s: float = config.INTERVALLE_ARRIVEE_S,
            dossier: Path = config.INCOMING_DIR, arret=None) -> list[Path]:
    """Dépose les IRM une par une, à intervalle_s secondes d'écart (temps réel)."""
    fichiers = []
    for i, (irm, h) in enumerate(zip(irms, horodatages(len(irms)))):
        if arret is not None and arret.is_set():
            break
        message = {k: irm[k] for k in ("patient_id", "site", "t1_rel", "masque_rel")}
        message["horodatage"] = h.isoformat()
        fichiers.append(deposer(message, dossier, config.STREAMING_DIR / "_tmp_simulateur"))
        log.info("IRM %d/%d déposée : %s (acquise à %s)%s", i + 1, len(irms), irm["patient_id"],
                 h.strftime("%H:%M"), " — en retard" if i == len(irms) - 1 and len(irms) >= 3 else "")
        if i < len(irms) - 1:
            time.sleep(intervalle_s)
    return fichiers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=config.N_IRM_STREAMING)
    parser.add_argument("--intervalle", type=float, default=config.INTERVALLE_ARRIVEE_S)
    args = parser.parse_args()
    irms = choisir_irm(args.n)
    simuler(irms, args.intervalle)


if __name__ == "__main__":
    main()
