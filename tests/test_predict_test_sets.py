import importlib.util
import json
import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
PROGRAMME_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation"
QUALITY_DIR = PROGRAMME_DIR / "substitute-quality-metrics"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# other experiments also have an analysis module, so the script gets its own only while it loads
_other_analysis = sys.modules.get("analysis")
sys.modules["analysis"] = load_module("substitute_quality_analysis", QUALITY_DIR / "analysis.py")
predict_test_sets = load_module("predict_test_sets", QUALITY_DIR / "predict_test_sets.py")
del sys.modules["analysis"]
if _other_analysis is not None:
    sys.modules["analysis"] = _other_analysis


def test_another_experiments_run_map_names_its_rebuilt_sets_and_predictions():
    run_map = yaml.safe_load(
        (PROGRAMME_DIR / "prompt-language-effect" / "configs" / "ablation-prompt-language.yaml").read_text(encoding="utf8")
    )

    rows = predict_test_sets.other_test_sets(run_map, "ssj500k", "tracked", ["gemma3-12b-native"], [0, 1])

    data = REPO_DIR / "data" / "experiments" / "prompt-language-effect"
    assert rows[1] == (
        "gemma3-12b-native-seed1",
        data / "generations/tracked/ssj500k/gemma3-12b-native/seed1-test-set.json",
        "gemma3-12b-native",
        1,
        data / "predictions/tracked/ssj500k/gemma3-12b-native-seed1.jsonl",
    )
    assert len(rows) == 2


def test_every_set_is_predicted_and_saved_before_the_first_one_is_logged(tmp_path, monkeypatch):
    rows = []
    for seed in (0, 1):
        test_set = tmp_path / f"seed{seed}.json"
        test_set.write_text(json.dumps([{"text": "Ana"}]), encoding="utf8")
        rows.append((f"original-{seed}", test_set, None, None))
    saved, saved_at_log = [], []

    def start_run(run_name, tags, nested=False):
        if nested:
            saved_at_log.append(len(saved))
        return nullcontext()

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://unused")
    monkeypatch.setattr(predict_test_sets, "mlflow", MagicMock(start_run=start_run))
    monkeypatch.setattr(predict_test_sets, "GLiNER", MagicMock())
    monkeypatch.setattr(predict_test_sets, "named_test_sets", lambda *_: rows)
    monkeypatch.setattr(predict_test_sets, "predict_sentences", lambda _, test_set, *__: test_set)
    monkeypatch.setattr(predict_test_sets, "save_sentences", lambda _, path: saved.append(path))
    monkeypatch.setattr(predict_test_sets, "score_sentences", lambda *_: {"exact": {"f1": 1.0}})

    predict_test_sets.main(
        Namespace(datasets=["ssj500k"], variants=[], seeds=None, config=None, limit=1, tier="scratch", use_cpu=True)
    )

    assert saved_at_log == [2, 2]
