import sys
from pathlib import Path

import pytest
import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
EARLIER_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "fixed-scoring-significance"
# the script imports its experiment's analysis module, as it does when run from its folder
sys.path.insert(0, str(EARLIER_DIR))

from predict_substituted_test_sets import copied_runs, run_map_runs  # noqa: E402


# ======================================
# Helpers
# ======================================


def write_experiment(folder: Path) -> Path:
    """An experiment folder with a two-variant, two-seed run map and its variants.yaml."""
    (folder / "configs").mkdir(parents=True)
    (folder / "variants.yaml").write_text(
        yaml.safe_dump({"variants": {"ref": {"round": "R1"}, "new": {"round": "R2", "parent": "ref"}}}, sort_keys=False),
        encoding="utf8",
    )
    run_map = folder / "configs" / "baseline-model.yaml"
    run_map.write_text(
        yaml.safe_dump({
            "paths": {
                "test_set": "gen/{tier}/{dataset}/{variant}/seed{seed}.json",
                "predictions": "pred/{tier}/{dataset}/{label_filter}/{variant}-seed{seed}.jsonl",
            },
            "prediction": {"conll2003": {"evaluator": "models/conll", "label_filters": ["none"]}},
            "generation": {"seeds": [0, 1]},
            "variants": {"ref": {"model": "a"}, "new": {"model": "b"}},
        }, sort_keys=False),
        encoding="utf8",
    )
    return run_map


# ======================================
# Tests
# ======================================


def test_run_map_names_one_test_set_per_variant_and_seed(tmp_path):
    run_map = write_experiment(tmp_path / "experiment")

    runs = run_map_runs(run_map, "conll2003", "tracked")

    assert [(run["id"], run["variant"], run["round"]) for run in runs] == [
        ("ref-seed0", "ref", "R1"),
        ("ref-seed1", "ref", "R1"),
        ("new-seed0", "new", "R2"),
        ("new-seed1", "new", "R2"),
    ]
    assert runs[3]["test_set_path"] == REPO_DIR / "gen/tracked/conll2003/new/seed1.json"
    assert runs[3]["predictions"] == {"none": REPO_DIR / "pred/tracked/conll2003/none/new-seed1.jsonl"}
    assert runs[3]["evaluator"] == "models/conll" and runs[3]["copied"] is None


def test_copied_runs_still_name_the_earlier_tracked_predictions():
    runs = copied_runs("conll2003", "tracked", None)
    if not runs[0]["test_set_path"].exists():
        pytest.skip(f"copied test sets not found in {runs[0]['test_set_path'].parent}")

    missing = [str(path) for run in runs for path in [run["test_set_path"], *run["predictions"].values()]
               if not path.exists()]

    assert len(runs) == 19 and not missing
