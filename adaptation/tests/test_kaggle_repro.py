"""Reproductibilité des notebooks Kaggle : commits épinglés, compte paramétrable, dataset de code reconstruit."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from adaptation.kaggle import build_code_dataset as bcd
from adaptation.kaggle import make_notebooks as mk
from adaptation.kaggle.compte import kaggle_username

REPO = Path(__file__).resolve().parents[2]
# Nombre de fichiers du dataset de code (hors VERSION.json) noté dans le VERSION.json des sorties de chaque run.
FILES_AT_COMMIT = {"5e5c4dc": 58, "7449c49": 65, "b34d483": 65, "dbf2f28": 87, "55ca5a7": 58}


@pytest.fixture(autouse=True)
def compte_kaggle(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle_config"))
    monkeypatch.setattr(mk, "USERNAME", None)
    return tmp_path / "kaggle_config"


def git_history_available():
    try:
        return all(subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{c}^{{commit}}"],
                                  capture_output=True).returncode == 0 for c in FILES_AT_COMMIT)
    except FileNotFoundError:
        return False


def expected_commits(notebook):
    source = "".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    line = next(l for l in source.splitlines() if l.startswith("EXPECTED_COMMIT = "))
    return eval(line.split("=", 1)[1].split("#")[0])


def test_compte_ordre_de_priorite(compte_kaggle, monkeypatch):
    with pytest.raises(SystemExit, match="Compte Kaggle inconnu"):
        kaggle_username()
    compte_kaggle.mkdir()
    (compte_kaggle / "kaggle.json").write_text(json.dumps({"username": "depuis-fichier", "key": "x"}))
    assert kaggle_username() == "depuis-fichier"
    monkeypatch.setenv("KAGGLE_USERNAME", "depuis-env")
    assert kaggle_username() == "depuis-env"
    assert kaggle_username("explicite") == "explicite"


def test_aucun_compte_en_dur():
    pattern = "|".join(("fayfa" + "hachicha", "anas" + "karim"))  # comptes des runs publiées, assemblés ici
    found = subprocess.run(["git", "-C", str(REPO), "grep", "-nIE", pattern, "--", "adaptation", "baselines",
                            ":!adaptation/outputs"], capture_output=True, text=True)
    assert found.stdout == ""
    assert mk.USERNAME is None


def test_metadonnees_avec_le_compte_donne(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "compte-test")
    metadata = mk.kernel_metadata("03_fda", "rq3-fda-pli0")
    assert metadata["id"] == "compte-test/rq3-fda-pli0"
    assert metadata["dataset_sources"] == ["compte-test/atlas-c1-processed", "compte-test/projet-avc-code"]
    with pytest.raises(SystemExit, match="Compte Kaggle inconnu"):
        monkeypatch.delenv("KAGGLE_USERNAME")
        mk.kernel_metadata("03_fda", "rq3-fda-pli0")


def test_notebooks_de_reference_epingles_et_a_jour(tmp_path, monkeypatch):
    """Les .ipynb versionnés sont ceux du générateur, chacun épinglé sur le commit de sa run publiée."""
    monkeypatch.setattr(mk, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_notebooks"])
    mk.main()  # sans --kernels-dir ni --colab-dir : aucun compte nécessaire
    expected = {name: mk.PINNED[technique] for name, technique, *_ in mk.RUNS}
    expected.update({mk.CONTINUAL[0]: mk.PINNED["continual"], mk.DIAG[0]: mk.PINNED["diag"]})
    for name, commit in expected.items():
        generated = (tmp_path / f"{name}.ipynb").read_text(encoding="utf-8")
        committed = (REPO / "adaptation" / "kaggle" / f"{name}.ipynb").read_text(encoding="utf-8")
        assert generated == committed.replace("\r\n", "\n"), f"{name}.ipynb à régénérer (make_notebooks.py)"
        assert expected_commits(json.loads(generated)) == commit, name
    assert mk.RESUME["commit"] == mk.PINNED["dann"]


def test_kernels_epingles_par_defaut_et_head_sur_demande(tmp_path, monkeypatch):
    monkeypatch.setattr(mk, "HERE", tmp_path / "ref")
    monkeypatch.setattr(sys, "argv", ["make_notebooks", "--kernels-dir", str(tmp_path / "k"), "--username", "compte-test"])
    mk.main()
    fda = json.loads((tmp_path / "k" / "03_fda" / "03_fda.ipynb").read_text(encoding="utf-8"))
    assert expected_commits(fda) == mk.PINNED["fda"]
    assert json.loads((tmp_path / "k" / "03_fda" / "kernel-metadata.json").read_text())["id"] == "compte-test/rq3-fda-pli0"
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    monkeypatch.setattr(sys, "argv", ["make_notebooks", "--kernels-dir", str(tmp_path / "h"), "--commit", "HEAD",
                                      "--username", "compte-test"])
    mk.main()
    fda = json.loads((tmp_path / "h" / "03_fda" / "03_fda.ipynb").read_text(encoding="utf-8"))
    assert expected_commits(fda) == head


@pytest.mark.skipif(not git_history_available(), reason="historique Git des commits épinglés absent")
@pytest.mark.parametrize("commit", sorted(FILES_AT_COMMIT))
def test_dataset_de_code_reconstruit_au_commit_epingle(commit):
    names, archive, version = bcd.build_archive(commit)
    assert version["commit"] == commit
    assert len(names) == FILES_AT_COMMIT[commit]  # même contenu que le dataset utilisé par la run
    assert "adaptation/train.py" in names and "splits.json" in names
    assert set(mk.PINNED.values()) <= set(FILES_AT_COMMIT)
