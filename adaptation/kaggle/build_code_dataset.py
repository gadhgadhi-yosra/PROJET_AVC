"""Prépare le dataset Kaggle privé `projet-avc-code` : le code commité, sans données ni sorties.

    .venv-dl\\Scripts\\python adaptation\\kaggle\\build_code_dataset.py                    # code de HEAD
    .venv-dl\\Scripts\\python adaptation\\kaggle\\build_code_dataset.py --commit 7449c49    # code d'une run publiée
    cd data\\kaggle_projet_avc_code ; kaggle datasets create -p . -r skip          # première fois
    cd data\\kaggle_projet_avc_code ; kaggle datasets version -p . -r skip -m "…"  # mises à jour

`projet_avc_code.zip` contient, depuis `git archive HEAD` (donc seulement des fichiers suivis par Git,
jamais `generalization/figures/`, `adaptation/runs/` ni `data/`) :
- `generalization/` et `adaptation/` ;
- `baselines/common.py` (métriques ISLES importées par adaptation/train.py) ;
- `analysis/center_distance.py` (distance de domaine, contrat C6, importée par adaptation/continual.py) ;
- `splits.json` (découpages, exigés par les configurations) ;
- `VERSION.json` : branche, commit et date, affichés par les notebooks.
Refuse de construire si `generalization/` ou `adaptation/` ont des modifications non commitées.

`--commit` reconstruit le dataset tel qu'il était pour une run publiée (commits épinglés dans
make_notebooks.PINNED) : archive de ce commit, avec la liste PATHS du script à ce commit, et VERSION.json
portant ce commit. Le compte Kaggle vient de `--username`, de KAGGLE_USERNAME ou de kaggle.json.
"""
import argparse
import ast
import io
import json
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

try:
    from adaptation.kaggle.compte import kaggle_username
except ModuleNotFoundError:  # lancé comme script : python adaptation\kaggle\build_code_dataset.py
    from compte import kaggle_username

REPO = Path(__file__).resolve().parents[2]
PATHS = ["generalization", "adaptation", "baselines/common.py", "analysis/center_distance.py", "splits.json"]
FORBIDDEN = (".nii", ".nii.gz", ".pt", ".pth", ".ckpt", ".npy", ".npz", ".png", ".jpg")


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def paths_at(commit):
    """Liste PATHS de ce script au commit donné (elle a changé au fil des runs) ; PATHS actuelle à défaut."""
    try:
        source = git("show", f"{commit}:adaptation/kaggle/build_code_dataset.py").decode("utf-8")
    except subprocess.CalledProcessError:
        return PATHS
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "PATHS" for target in node.targets):
            return ast.literal_eval(node.value)
    return PATHS


def build_archive(commit="HEAD"):
    """(noms, archive zip en mémoire, informations VERSION.json) du code au commit donné."""
    paths = PATHS if commit == "HEAD" else paths_at(commit)
    archive = zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", commit, *paths)))
    names = [name for name in archive.namelist() if not name.endswith("/")]
    forbidden = [name for name in names if name.lower().endswith(FORBIDDEN)]
    if forbidden:
        raise SystemExit(f"Fichiers interdits dans l'archive : {forbidden[:5]}")
    branch = git("rev-parse", "--abbrev-ref", "HEAD").decode().strip() if commit == "HEAD" else "commit épinglé"
    version = dict(branche=branch,
                   commit=git("rev-parse", "--short", commit).decode().strip(),
                   message=git("log", "-1", "--format=%s", commit).decode().strip(),
                   date=datetime.now().isoformat(timespec="seconds"), fichiers=len(names))
    return names, archive, version


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "data" / "kaggle_projet_avc_code")
    parser.add_argument("--username", help="compte Kaggle (défaut : KAGGLE_USERNAME, puis kaggle.json)")
    parser.add_argument("--commit", default="HEAD", help="commit à empaqueter (défaut : HEAD)")
    args = parser.parse_args()
    username = kaggle_username(args.username)

    if args.commit == "HEAD" and git("status", "--porcelain", "--", "generalization", "adaptation").strip():
        raise SystemExit("Modifications non commitées dans generalization/ ou adaptation/ : commiter d'abord")
    names, archive, version = build_archive(args.commit)
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output / "projet_avc_code.zip", "w", zipfile.ZIP_DEFLATED) as out:
        for name in names:
            out.writestr(name, archive.read(name))
        out.writestr("VERSION.json", json.dumps(version, indent=2, ensure_ascii=False) + "\n")
    metadata = {"title": "Projet AVC - code (privé)", "id": f"{username}/projet-avc-code",
                "subtitle": "generalization/ et adaptation/ du projet AVC, sans données ni sorties",
                "description": "Code du projet, pour les notebooks Kaggle privés de l'équipe. Aucune donnée patient.",
                "licenses": [{"name": "other"}]}
    (args.output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    size = (args.output / "projet_avc_code.zip").stat().st_size
    print(json.dumps(version, ensure_ascii=False), f"{size / 1e3:.0f} ko")


if __name__ == "__main__":
    main()
