"""Résultats RQ3 par sujet versionnés (adaptation/outputs/rq3/par_sujet) et leur export."""
import csv
import json
from pathlib import Path

import pytest

from adaptation.aggregate_rq3 import (COMPARISONS, ablation_table, direct_comparisons, load_results, per_center,
                                      per_size)
from adaptation.export_par_sujet import KEPT, export
from adaptation.train import RESULT_COLUMNS

REPO = Path(__file__).resolve().parents[2]
RQ3 = REPO / "adaptation" / "outputs" / "rq3"
PAR_SUJET = RQ3 / "par_sujet"
TECHNIQUES = ["baseline", "intensity", "bigaug", "fda", "histogram_matching", "dann"]


def read_text(path):
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_every_technique_covers_the_fold0_tests():
    splits = json.loads((REPO / "splits.json").read_text(encoding="utf-8"))
    expected = {"id_test": set(splits["folds"][0]["id_test"]), "ood_test": set(splits["ood_test"])}
    for technique in TECHNIQUES:
        for split, cases in expected.items():
            with (PAR_SUJET / technique / f"resultats_{split}.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            assert {r["case_id"] for r in rows} == cases, (technique, split)
            assert len(rows) == len(cases), (technique, split)
            assert {r["technique"] for r in rows} == {technique}
    for split in expected:
        assert (PAR_SUJET / "baseline" / f"resultats_{split}_tent.csv").exists()


def test_reaggregation_gives_the_versioned_tables(tmp_path):
    """Les CSV par sujet suffisent à retrouver, à l'identique, les tableaux RQ3 versionnés."""
    rows = load_results([PAR_SUJET])
    tables = {
        "tableau_rq3.csv": ablation_table(rows, 10000),
        "par_centre.csv": per_center(rows),
        "par_taille.csv": per_size(rows),
    }
    tables["comparaisons.csv"], tables["comparaisons_par_centre.csv"] = direct_comparisons(rows, COMPARISONS, 10000)
    for name, table in tables.items():
        table.to_csv(tmp_path / name, index=False)
        assert read_text(tmp_path / name) == read_text(RQ3 / name), name


def write_run(folder, technique, extra_tent=False):
    folder.mkdir(parents=True)
    values = dict(model="unet3d", fold="0", case_id="R001_s001", site="R001", days_post_stroke="1.0",
                  dice="0.12345678901234567", hd95_mm="", abs_vol_diff_ml="1.5", lesion_f1="0.5",
                  lesion_count_diff="2", gt_ml="3.25", pred_ml="4.0", seconds="1.43")
    suffixes = [("", technique)] + ([("_tent", f"{technique}+tent")] if extra_tent else [])
    for suffix, name in suffixes:
        for split in ("id_test", "ood_test"):
            with (folder / f"resultats_{split}{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, RESULT_COLUMNS, lineterminator="\r\n")
                writer.writeheader()
                writer.writerow(dict(values, technique=name, split=split))


def test_export_keeps_values_and_drops_constant_columns(tmp_path):
    write_run(tmp_path / "runs" / "a" / "runs" / "unet3d_baseline_pli0", "baseline", extra_tent=True)
    write_run(tmp_path / "runs" / "b", "fda")
    written = export([tmp_path / "runs" / "a", tmp_path / "runs" / "b"], tmp_path / "out")
    assert sorted(p.relative_to(tmp_path / "out").as_posix() for p in written) == [
        "baseline/resultats_id_test.csv", "baseline/resultats_id_test_tent.csv",
        "baseline/resultats_ood_test.csv", "baseline/resultats_ood_test_tent.csv",
        "fda/resultats_id_test.csv", "fda/resultats_ood_test.csv"]
    text = (tmp_path / "out" / "baseline" / "resultats_ood_test.csv").read_bytes().decode("utf-8")
    assert "\r" not in text
    header, line = text.splitlines()
    assert header.split(",") == list(KEPT)
    assert line == "baseline,R001_s001,R001,ood_test,1.0,0.12345678901234567,,1.5,0.5,2,3.25,4.0"


def test_export_refuses_the_same_technique_twice(tmp_path):
    write_run(tmp_path / "a", "baseline")
    write_run(tmp_path / "b", "baseline")
    with pytest.raises(SystemExit, match="deux fois"):
        export([tmp_path / "a", tmp_path / "b"], tmp_path / "out")
