import fnmatch
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "new-models-substitution"
sys.path.insert(0, str(EXPERIMENT_DIR))

import generate_substituted_test_sets as generation  # noqa: E402


def test_model_weights_sizes_the_downloaded_copy_when_the_repo_holds_another(monkeypatch, tmp_path):
    # the repo lists a second weight copy that was left undownloaded, as for gpt-oss
    snapshot = tmp_path / "snapshots" / "abc123"
    (snapshot / "original").mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model-00001-of-00001.safetensors").write_bytes(b"0" * 2048)
    repo_files = ["config.json", "model-00001-of-00001.safetensors", "original/model.safetensors"]

    def cached_snapshot(model, local_files_only, allow_patterns):
        # the Hugging Face cache refuses a request for any file it lacks
        wanted = [f for f in repo_files if any(fnmatch.fnmatch(f, p) for p in allow_patterns)]
        if any(not (snapshot / f).exists() for f in wanted):
            raise FileNotFoundError(f"incomplete snapshot for {model}")
        return str(snapshot)

    monkeypatch.setattr(generation, "snapshot_download", cached_snapshot)

    revision, gigabytes = generation.model_weights("openai/gpt-oss-20b")

    assert revision == "abc123"
    assert gigabytes == pytest.approx(2048 / generation.BYTES_PER_GIGABYTE)
