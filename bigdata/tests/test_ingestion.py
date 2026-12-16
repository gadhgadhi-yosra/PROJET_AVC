"""Tests de l'agrégation par blocs et de l'ingestion Spark."""
import nibabel as nib
import numpy as np
import pytest

from src import ingestion


def _lecteur(t1, masque):
    return lambda z0, z1: (t1[:, :, z0:z1], masque[:, :, z0:z1])


def test_taille_bloc():
    assert ingestion.taille_bloc((1.0, 1.0, 1.0), 2.0) == (2, 2, 2)
    assert ingestion.taille_bloc((0.5, 0.47, 0.47), 2.0) == (4, 4, 4)
    assert ingestion.taille_bloc((0.94, 3.0, 0.94), 2.0) == (2, 1, 2)


def test_moyenne_et_label_par_bloc():
    t1 = np.zeros((4, 4, 4), np.float32)
    t1[:2, :2, :2] = np.arange(8).reshape(2, 2, 2)   # bloc (0,0,0) : 7 voxels non nuls sur 8
    masque = np.zeros_like(t1, np.uint8)
    masque[:2, :2, 0] = 1                              # 4 voxels sur 8 -> frac 0.5
    df = ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.5, 0.5)
    b = df[(df.x == 0) & (df.y == 0) & (df.z == 0)].iloc[0]
    assert b.intensite == pytest.approx(3.5)
    assert b.frac_cerveau == pytest.approx(7 / 8)
    assert b.frac_lesion == pytest.approx(0.5)
    assert b.label == 1
    assert len(df) == 1   # les autres blocs sont vides


def test_conservation_de_la_lesion_et_bloc_lesion_hors_cerveau_garde():
    rng = np.random.default_rng(0)
    t1 = rng.uniform(1, 100, (9, 7, 5)).astype(np.float32)   # dimensions non multiples du bloc
    t1[:3] = 0                                                # zone hors cerveau
    masque = (rng.uniform(size=t1.shape) > 0.8).astype(np.uint8)
    df = ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.5, 0.5)
    # somme des proportions x 8 voxels par bloc = nombre de voxels de lésion d'origine
    assert round(df.frac_lesion.sum() * 8) == masque.sum()
    assert (df[df.frac_cerveau < 0.5].frac_lesion > 0).all()


def test_seuil_lesion():
    t1 = np.ones((2, 2, 2), np.float32)
    masque = np.zeros((2, 2, 2), np.uint8)
    masque[0, 0, 0] = 1   # 1/8 de lésion
    assert ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.5, 0.5).label.sum() == 0
    assert ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.1, 0.5).label.sum() == 1


def test_manifeste_reparti_en_alternance(spark, tmp_path):
    patients = [{"patient_id": f"p{i}", "t1_rel": "a", "masque_rel": "b"} for i in range(10)]
    df = ingestion.manifeste_spark(spark, patients, tmp_path, parallelisme=4)
    assert df.rdd.getNumPartitions() == 4
    parts = df.rdd.glom().map(lambda ls: [r.patient_id for r in ls]).collect()
    assert parts == [["p0", "p4", "p8"], ["p1", "p5", "p9"], ["p2", "p6"], ["p3", "p7"]]


def test_ingestion_spark_bout_en_bout(spark, tmp_path):
    atlas = tmp_path / "atlas"
    patients = []
    rng = np.random.default_rng(1)
    # sub-2 : petite lésion à cheval sur 8 blocs de 4x4x4, aucun n'atteint le seuil de 0.5
    cas = [(1.0, slice(2, 6)), (0.5, slice(4, 12)), (0.5, slice(2, 6))]
    for i, (zoom, zone) in enumerate(cas):
        dossier = atlas / f"P{i}"
        dossier.mkdir(parents=True)
        forme = (8, 8, 8) if zoom == 1.0 else (16, 16, 16)
        t1 = rng.uniform(1, 50, forme).astype(np.float32)
        masque = np.zeros(forme, np.uint8)
        masque[zone, zone, zone] = 1
        aff = np.diag([zoom, zoom, zoom, 1.0])
        nib.save(nib.Nifti1Image(t1, aff), dossier / "t1.nii.gz")
        nib.save(nib.Nifti1Image(masque, aff), dossier / "m.nii.gz")
        patients.append({"patient_id": f"sub-{i}", "t1_rel": f"P{i}/t1.nii.gz", "masque_rel": f"P{i}/m.nii.gz"})

    sortie = tmp_path / "voxels"
    ingestion.ingerer(spark, patients, atlas, sortie)
    assert {p.name for p in sortie.iterdir() if p.is_dir()} == {f"patient_id=sub-{i}" for i in range(3)}
    df = spark.read.parquet(str(sortie))
    assert df.filter("patient_id = 'sub-0'").count() == 64        # grille 4x4x4 (bloc 2)
    assert df.filter("patient_id = 'sub-1'").count() == 64        # grille 4x4x4 (bloc 4)

    controle = ingestion.controler_lesions(spark, patients, atlas, sortie).set_index("patient_id")
    assert (controle.lesion_reconstituee == controle.n_lesion_natif).all()
    assert list(controle.statut) == ["ok", "ok", "DISPARUE au seuil"]
    assert controle.loc["sub-1", "bloc_x"] == 4
    assert controle.loc["sub-1", "n_blocs_label1"] == 8
