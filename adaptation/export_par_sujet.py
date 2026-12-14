"""Copie allégée des résultats RQ3 par sujet, à versionner dans adaptation/outputs/rq3/par_sujet/.

    .venv-dl\\Scripts\\python -m adaptation.export_par_sujet data\\kaggle_sorties\\rq3-baseline-fp32-pli0 ^
        data\\kaggle_sorties\\rq3-intensity-pli0 data\\kaggle_sorties\\rq3-bigaug-pli0 data\\kaggle_sorties\\rq3-fda-pli0 ^
        data\\kaggle_sorties\\rq3-histogram-matching-pli0 data\\kaggle_sorties\\rq3-dann-v2-reprise-pli0

Pour chaque run, les fichiers `resultats_<split>[_tent].csv` (une ligne par sujet) sont recopiés dans
`par_sujet/<technique>/` sous le même nom, sans les colonnes `model`, `fold` (constantes : unet3d, pli 0) et
`seconds` (durée d'inférence). Les valeurs sont recopiées telles quelles, sans conversion numérique :
`aggregate_rq3` relu sur ce dossier redonne exactement les tableaux de adaptation/outputs/rq3/.
Les sorties contiennent les identifiants de sujets ATLAS (déjà présents dans splits.json), aucune image.
"""
import argparse
import csv
import io
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "adaptation" / "outputs" / "rq3" / "par_sujet"
RESULT_FILE = re.compile(r"^resultats_(id_test|ood_test)(_tent)?\.csv$")
DROPPED = ("model", "fold", "seconds")
KEPT = ("technique", "case_id", "site", "split", "days_post_stroke", "dice", "hd95_mm", "abs_vol_diff_ml",
        "lesion_f1", "lesion_count_diff", "gt_ml", "pred_ml")


def result_files(run_dir):
    """Fichiers resultats_*.csv d'un dossier de run (recherche récursive), triés par nom."""
    files = sorted(p for p in Path(run_dir).rglob("*.csv") if RESULT_FILE.match(p.name))
    if not files:
        raise SystemExit(f"Aucun fichier resultats_*.csv sous {run_dir}")
    names = [p.name for p in files]
    if len(set(names)) != len(names):
        raise SystemExit(f"Plusieurs fichiers de même nom sous {run_dir} : préciser le dossier de la run")
    return files


def light_rows(path):
    """En-tête et lignes réduites aux colonnes KEPT, valeurs inchangées."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in KEPT if c not in reader.fieldnames]
        if missing:
            raise SystemExit(f"{path} : colonnes manquantes {missing}")
        unexpected = [c for c in reader.fieldnames if c not in KEPT and c not in DROPPED]
        if unexpected:
            raise SystemExit(f"{path} : colonnes inattendues {unexpected}")
        return [[row[c] for c in KEPT] for row in reader]


def run_technique(files):
    """Technique de la run : celle des fichiers sans TENT (une seule valeur attendue)."""
    techniques = set()
    for path in files:
        if not path.stem.endswith("_tent"):
            techniques |= {row[0] for row in light_rows(path)}
    if len(techniques) != 1:
        raise SystemExit(f"Une technique attendue par run, trouvé {sorted(techniques)} ({files[0].parent})")
    return techniques.pop()


def export(run_dirs, output=DEFAULT_OUTPUT):
    """Écrit par_sujet/<technique>/resultats_*.csv ; renvoie les chemins écrits."""
    output = Path(output)
    written, seen = [], set()
    for run_dir in run_dirs:
        files = result_files(run_dir)
        technique = run_technique(files)
        if technique in seen:
            raise SystemExit(f"Technique {technique} fournie deux fois")
        seen.add(technique)
        target = output / technique
        target.mkdir(parents=True, exist_ok=True)
        for path in files:
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator="\n")
            writer.writerow(KEPT)
            writer.writerows(light_rows(path))
            (target / path.name).write_text(buffer.getvalue(), encoding="utf-8", newline="")
            written.append(target / path.name)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="dossier de sortie de chaque run retenue dans le tableau RQ3")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    for path in export(args.runs, args.output):
        print(path)


if __name__ == "__main__":
    main()
