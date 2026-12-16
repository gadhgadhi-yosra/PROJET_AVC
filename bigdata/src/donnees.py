"""Étape 2 : sélection d'un sous-ensemble de patients ATLAS v3.

Les IRM ne sont pas copiées : on écrit seulement un manifeste (CSV) avec, pour chaque
patient, les chemins relatifs à ATLAS_DIR et les métadonnées utiles pour la suite.

Usage : python -m src.donnees [--n-patients 40] [--seed 42]
"""
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib

from src import config

log = config.get_logger("donnees")


@dataclass
class Patient:
    patient_id: str
    site: str
    t1_rel: str          # chemin relatif à ATLAS_DIR
    masque_rel: str
    jours_post_avc: float | None
    dim_x: int = 0
    dim_y: int = 0
    dim_z: int = 0


def lire_metadonnees(chemin: Path) -> dict:
    """Lit le petit CSV de métadonnées fourni avec chaque sujet (une ligne)."""
    if not chemin.exists():
        return {}
    with chemin.open(newline="", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return lignes[0] if lignes else {}


def _vers_float(valeur: str | None) -> float | None:
    try:
        return float(valeur) if valeur not in (None, "") else None
    except ValueError:
        return None


def decouvrir_patients(atlas_dir: Path) -> list[Patient]:
    """Liste les sujets qui ont à la fois une IRM T1 et un masque de lésion."""
    patients = []
    for t1 in sorted(atlas_dir.glob(config.MOTIF_T1)):
        prefixe = t1.name.removesuffix(config.SUFFIXE_T1)
        masque = t1.with_name(prefixe + config.SUFFIXE_MASQUE)
        if not masque.exists():
            log.warning("Masque absent pour %s, sujet ignoré", prefixe)
            continue
        meta = lire_metadonnees(t1.with_name(prefixe + config.SUFFIXE_META))
        site = meta.get("SITE") or t1.relative_to(atlas_dir).parts[0]
        patients.append(Patient(
            patient_id=prefixe.split("_")[0],        # sub-r001s001
            site=site,
            t1_rel=t1.relative_to(atlas_dir).as_posix(),
            masque_rel=masque.relative_to(atlas_dir).as_posix(),
            jours_post_avc=_vers_float(meta.get("DAYS_POST_STROKE")),
        ))
    return patients


def selectionner(patients: list[Patient], n: int, seed: int) -> list[Patient]:
    """Tirage aléatoire reproductible de n patients (indépendant de l'ordre d'entrée)."""
    if n > len(patients):
        raise ValueError(f"{n} patients demandés mais seulement {len(patients)} disponibles")
    tries = sorted(patients, key=lambda p: p.patient_id)
    choisis = random.Random(seed).sample(tries, n)
    return sorted(choisis, key=lambda p: p.patient_id)


def verifier_entetes(patients: list[Patient], atlas_dir: Path) -> list[Patient]:
    """Contrôle léger : lecture des en-têtes NIfTI seulement (pas des volumes)."""
    valides = []
    for p in patients:
        t1 = nib.load(atlas_dir / p.t1_rel)
        masque = nib.load(atlas_dir / p.masque_rel)
        if t1.shape != masque.shape:
            log.warning("%s : dimensions IRM %s et masque %s différentes, exclu", p.patient_id, t1.shape, masque.shape)
            continue
        p.dim_x, p.dim_y, p.dim_z = (int(d) for d in t1.shape)
        valides.append(p)
    return valides


def ecrire_manifeste(patients: list[Patient], chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(patients[0]).keys()))
        writer.writeheader()
        for p in patients:
            writer.writerow(asdict(p))


def lire_manifeste(chemin: Path = config.MANIFESTE_PATH) -> list[dict]:
    with chemin.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def preparer_sous_ensemble(n: int = config.N_PATIENTS, seed: int = config.SEED,
                           atlas_dir: Path = config.ATLAS_DIR,
                           sortie: Path = config.MANIFESTE_PATH) -> list[Patient]:
    log.info("Dossier ATLAS : %s", atlas_dir)
    if not atlas_dir.is_dir():
        raise FileNotFoundError(f"Dossier ATLAS introuvable : {atlas_dir} (variable AVC_ATLAS_DIR)")
    tous = decouvrir_patients(atlas_dir)
    log.info("%d sujets complets trouvés dans %d centres", len(tous), len({p.site for p in tous}))
    choisis = verifier_entetes(selectionner(tous, n, seed), atlas_dir)
    ecrire_manifeste(choisis, sortie)
    log.info("%d patients retenus (seed=%d), %d centres représentés", len(choisis), seed,
             len({p.site for p in choisis}))
    log.info("Manifeste écrit : %s", sortie)
    return choisis


def main() -> None:
    parser = argparse.ArgumentParser(description="Sélection du sous-ensemble de patients")
    parser.add_argument("--n-patients", type=int, default=config.N_PATIENTS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    preparer_sous_ensemble(args.n_patients, args.seed)


if __name__ == "__main__":
    main()
