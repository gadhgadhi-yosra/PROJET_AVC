"""Tests de la sélection des patients sur une petite arborescence ATLAS factice."""
import numpy as np
import nibabel as nib
import pytest

from src import config, donnees


def _creer_sujet(racine, site, sujet, forme=(4, 5, 6), masque=True, forme_masque=None):
    anat = racine / site / sujet / "ses-1" / "anat"
    anat.mkdir(parents=True)
    prefixe = f"{sujet}_ses-1"
    nib.save(nib.Nifti1Image(np.ones(forme, np.int16), np.eye(4)), anat / (prefixe + config.SUFFIXE_T1))
    if masque:
        m = np.zeros(forme_masque or forme, np.uint8)
        nib.save(nib.Nifti1Image(m, np.eye(4)), anat / (prefixe + config.SUFFIXE_MASQUE))
    (anat / (prefixe + config.SUFFIXE_META)).write_text(
        f"SESSION_ID,ATLAS2_DATASET,DAYS_POST_STROKE,CHRONICITY,SITE\n{prefixe},Training,120.0,,{site}\n",
        encoding="utf-8")


@pytest.fixture
def atlas(tmp_path):
    for i in range(6):
        _creer_sujet(tmp_path, f"R00{i % 3}", f"sub-r00{i % 3}s00{i}")
    _creer_sujet(tmp_path, "R009", "sub-r009s001", masque=False)                 # sans masque
    _creer_sujet(tmp_path, "R009", "sub-r009s002", forme_masque=(4, 5, 7))      # dimensions incohérentes
    return tmp_path


def test_decouverte_ignore_sujets_sans_masque(atlas):
    patients = donnees.decouvrir_patients(atlas)
    ids = {p.patient_id for p in patients}
    assert len(patients) == 7
    assert "sub-r009s001" not in ids
    p = next(p for p in patients if p.patient_id == "sub-r000s000")
    assert p.site == "R000" and p.jours_post_avc == 120.0
    assert p.t1_rel.startswith("R000/sub-r000s000/")


def test_selection_reproductible_et_independante_de_l_ordre(atlas):
    patients = donnees.decouvrir_patients(atlas)
    a = donnees.selectionner(patients, 3, seed=42)
    b = donnees.selectionner(list(reversed(patients)), 3, seed=42)
    assert [p.patient_id for p in a] == [p.patient_id for p in b]
    assert len({p.patient_id for p in a}) == 3


def test_selection_trop_grande(atlas):
    with pytest.raises(ValueError):
        donnees.selectionner(donnees.decouvrir_patients(atlas), 50, seed=1)


def test_verification_exclut_dimensions_incoherentes(atlas, tmp_path):
    patients = donnees.decouvrir_patients(atlas)
    valides = donnees.verifier_entetes(patients, atlas)
    assert "sub-r009s002" not in {p.patient_id for p in valides}
    assert (valides[0].dim_x, valides[0].dim_y, valides[0].dim_z) == (4, 5, 6)


def test_manifeste_aller_retour(atlas, tmp_path):
    sortie = tmp_path / "out" / "manifeste.csv"
    choisis = donnees.preparer_sous_ensemble(n=4, seed=7, atlas_dir=atlas, sortie=sortie)
    lignes = donnees.lire_manifeste(sortie)
    assert [l["patient_id"] for l in lignes] == [p.patient_id for p in choisis]
