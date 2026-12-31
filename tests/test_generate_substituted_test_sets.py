import fnmatch
import sys
from pathlib import Path

import pytest
import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "new-models-substitution"
QUALITY_DIR = EXPERIMENT_DIR.parent / "substitute-quality-metrics"
PROMPT_DIR = EXPERIMENT_DIR.parent / "prompt-language-effect"
sys.path.insert(0, str(EXPERIMENT_DIR))

import generate_substituted_test_sets as generation  # noqa: E402

from src.utils.vllm_label_generator import PROMPTS  # noqa: E402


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


def test_a_config_sends_its_runs_to_the_experiment_that_holds_it():
    experiment_dir, mlflow_experiment, variants_path = generation.config_experiment(
        QUALITY_DIR / "configs" / "generation.yaml"
    )

    assert experiment_dir == QUALITY_DIR
    assert mlflow_experiment == "anonipy-evaluation/substitute-quality-metrics"
    assert variants_path == QUALITY_DIR / "variants.yaml"


def test_the_quality_experiment_generates_every_variant_with_the_earlier_settings():
    # D5: the earlier substitutes are reused, so the settings must not move
    earlier = yaml.safe_load((EXPERIMENT_DIR / "configs" / "baseline-model.yaml").read_text(encoding="utf8"))
    quality = yaml.safe_load((QUALITY_DIR / "configs" / "generation.yaml").read_text(encoding="utf8"))
    declared = yaml.safe_load((QUALITY_DIR / "variants.yaml").read_text(encoding="utf8"))["variants"]

    assert quality["generation"] == earlier["generation"]
    assert set(quality["variants"]) == set(declared)
    assert {name: earlier["variants"][name] for name in declared} == quality["variants"]


def test_the_prompt_experiment_changes_only_the_prompt_of_each_model():
    earlier = yaml.safe_load((QUALITY_DIR / "configs" / "generation.yaml").read_text(encoding="utf8"))
    config = yaml.safe_load((PROMPT_DIR / "configs" / "ablation-prompt-language.yaml").read_text(encoding="utf8"))
    declared = yaml.safe_load((PROMPT_DIR / "variants.yaml").read_text(encoding="utf8"))["variants"]
    earlier_settings = {settings["model"]: settings for settings in earlier["variants"].values()}

    assert config["generation"] == earlier["generation"]
    assert set(config["variants"]) <= set(declared)
    for name, settings in config["variants"].items():
        prompt = settings.pop("prompt")
        assert prompt in PROMPTS and name.endswith(f"-{prompt}")
        assert settings == earlier_settings[settings["model"]]


def test_model_weights_sizes_the_older_weight_files_when_a_repo_has_no_safetensors(monkeypatch, tmp_path):
    (tmp_path / "pytorch_model-00001-of-00001.bin").write_bytes(b"0" * 2048)
    monkeypatch.setattr(generation, "snapshot_download", lambda *args, **kwargs: str(tmp_path))

    _, gigabytes = generation.model_weights("Open-Orca/Mistral-7B-OpenOrca")

    assert gigabytes == pytest.approx(2048 / generation.BYTES_PER_GIGABYTE)


def test_the_paper_models_differ_only_in_the_prompt():
    configs = EXPERIMENT_DIR.parent / "prompt-language-paper-models" / "configs"
    run_map = yaml.safe_load((configs / "ablation-translated-prompt.yaml").read_text(encoding="utf8"))
    declared = yaml.safe_load((configs.parent / "variants.yaml").read_text(encoding="utf8"))["variants"]
    parent = yaml.safe_load((PROMPT_DIR / "configs" / "ablation-prompt-language.yaml").read_text(encoding="utf8"))

    assert run_map["generation"] == parent["generation"]
    assert list(run_map["variants"]) == list(declared)
    for name in (n for n in declared if n.endswith("-named")):
        named, native = run_map["variants"][name], run_map["variants"][name.replace("-named", "-native")]
        assert {**named, "prompt": "native"} == native and named["prompt"] == "named"


def test_every_paper_model_variant_is_rated_in_one_group():
    folder = EXPERIMENT_DIR.parent / "prompt-language-paper-models"
    judge = yaml.safe_load((folder / "configs" / "judge-substitute-fit.yaml").read_text(encoding="utf8"))
    declared = yaml.safe_load((folder / "variants.yaml").read_text(encoding="utf8"))["variants"]

    rated = [v for members in judge["groups"].values() for v in members if v not in judge["stored_variants"]]
    assert sorted(rated) == sorted(declared)
