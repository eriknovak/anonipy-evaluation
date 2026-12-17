import importlib.util
import sys
from pathlib import Path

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
other_test_sets = load_module("predict_test_sets", QUALITY_DIR / "predict_test_sets.py").other_test_sets
del sys.modules["analysis"]
if _other_analysis is not None:
    sys.modules["analysis"] = _other_analysis


def test_another_experiments_run_map_names_its_rebuilt_sets_and_predictions():
    run_map = yaml.safe_load(
        (PROGRAMME_DIR / "prompt-language-effect" / "configs" / "ablation-prompt-language.yaml").read_text(encoding="utf8")
    )

    rows = other_test_sets(run_map, "ssj500k", "tracked", ["gemma3-12b-native"], [0, 1])

    data = REPO_DIR / "data" / "experiments" / "prompt-language-effect"
    assert rows[1] == (
        "gemma3-12b-native-seed1",
        data / "generations/tracked/ssj500k/gemma3-12b-native/seed1-test-set.json",
        "gemma3-12b-native",
        1,
        data / "predictions/tracked/ssj500k/gemma3-12b-native-seed1.jsonl",
    )
    assert len(rows) == 2
