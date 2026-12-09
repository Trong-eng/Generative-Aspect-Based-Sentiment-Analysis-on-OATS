import json

import pytest
import yaml

from capstone.config import load_config
from capstone.data.serialization import sha256_file
from capstone.training import trainer
from experiments import run_bart_comparison as runner


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def pair(tmp_path, monkeypatch):
    filename = "paraphrase_bart_hotels.yaml"
    config_text = (runner.ROOT / "configs" / filename).read_text(encoding="utf-8")
    config_path = tmp_path / "configs" / filename
    config_path.parent.mkdir()
    config_path.write_text(config_text, encoding="utf-8")
    config = load_config(config_path)
    baseline = tmp_path / "archives" / "paraphrase_t5_hotels_seed42"
    baseline.mkdir(parents=True)
    t5_text = config_text.replace("paraphrase_bart_hotels", "paraphrase_t5_hotels").replace("facebook/bart-base", "t5-base")
    (baseline / "config.yaml").write_text(t5_text, encoding="utf-8")
    sources, splits = {}, {}
    for split in ("train", "dev", "test"):
        path = config["paths"]["raw_data"] / "hotels/quads" / f"{split}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(split, encoding="utf-8")
        sources[f"provided_{split}_txt"] = sha256_file(path)
        splits[split] = sha256_file(path)

    meta = {"model_backbone": "t5-base", "domain": "hotels", "seed": 42, "split_mode": "provided_split",
            "source_fingerprints": sources, "split_fingerprints": splits}
    _write(baseline / "metadata.json", meta)
    _write(baseline / "evaluation/run_metadata.json",
           dict(meta, split="test", model_type="paraphrase", split_fingerprint=splits["test"],
                dataset_identity={"source_fingerprints": sources}))
    _write(baseline / "evaluation/metrics.json", {"precision": 0.3, "recall": 0.4, "f1": 0.35})
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_require_gpu", lambda: None)
    return config, baseline, splits


def test_preflight_is_read_only_and_rejects_raw_drift(pair, monkeypatch):
    config, baseline, _ = pair
    args = ["--check-only", "--baseline-root", str(baseline.parent)]
    monkeypatch.setattr(runner, "_run", lambda *args: pytest.fail("preflight invoked a stage"))
    runner.main(args)
    assert not config["paths"]["output_dir"].parent.exists()
    path = config["paths"]["raw_data"] / "hotels/quads/train.txt"
    path.write_text("other train split", encoding="utf-8")
    with pytest.raises(ValueError, match="Raw hotels TXT"):
        runner.main(args)


def test_preflight_requires_the_evaluated_t5_protocol(pair):
    config, baseline, _ = pair
    path = baseline / "config.yaml"
    archived = yaml.safe_load(path.read_text(encoding="utf-8"))
    archived["training"]["epochs"] = 1
    path.write_text(yaml.safe_dump(archived), encoding="utf-8")
    with pytest.raises(ValueError, match="Baseline training"):
        runner._check_baseline(config, baseline)


def test_partial_training_is_preserved(pair):
    config, _, _ = pair
    root = config["paths"]["output_dir"]
    _write(root / "best_checkpoint.json", {"path": "checkpoints/checkpoint-epoch-001"})
    with pytest.raises(ValueError, match="Incomplete BART training"):
        runner._trained_checkpoint(config)
    assert (root / "best_checkpoint.json").exists()


def test_retry_reuses_splits_and_training_then_reevaluates_selected_weights(pair, monkeypatch):
    config, baseline, splits = pair
    root = config["paths"]["output_dir"]
    best = "checkpoints/checkpoint-epoch-001"
    calls = []

    def stage(module, *args):
        calls.append(module)
        if module == "prepare_data":
            prepared = config["paths"]["processed_data"] / "hotels"
            prepared.mkdir(parents=True)
            raw = config["paths"]["raw_data"] / "hotels/quads"
            source_paths = {f"provided_{split}_txt": str(raw / f"{split}.txt") for split in splits}
            for split in splits:
                (prepared / f"{split}.jsonl").write_bytes((raw / f"{split}.txt").read_bytes())
            _write(prepared / "metadata.json", {
                "split_fingerprints": splits, "domain": "hotels", "split_mode": "provided_split",
                "dataset_version": config["dataset"]["version"], "sentiment_mode": "paper_compatible",
                "cleaning_configuration": config["cleaning"], "source_paths": source_paths,
                "source_fingerprints": {key: sha256_file(path) for key, path in source_paths.items()},
            })
        if module == "train":
            _write(root / "metadata.json", {"checkpoint": best})
            _write(root / "training_summary.json", {"best_checkpoint": best, "epochs_completed": 20})
            _write(root / "best_checkpoint.json", {"path": best})
            (root / "config.yaml").write_bytes(config["_config_path"].read_bytes())
            _write(root / best / "model.safetensors", "weights")
        if module == "evaluate":
            for name in ("run_metadata.json", "metrics.json", "predictions.jsonl"):
                _write(root / "evaluation" / name, {})

    monkeypatch.setattr(runner, "_run", stage)
    runner._run_pair(config, baseline, splits)
    assert calls == ["prepare_data", "train", "evaluate", "compare"]
    calls.clear()
    runner._run_pair(config, baseline, splits)
    assert calls == ["evaluate", "compare"]


def test_trainer_cli_forwards_output_directory(monkeypatch, tmp_path, capsys):
    checkpoint = tmp_path / "external" / "checkpoints" / "checkpoint-epoch-001"

    def train(config_path, *, output_dir=None):
        assert config_path == "configs/paraphrase_bart_hotels.yaml"
        assert output_dir is not None
        assert str(output_dir) == str(checkpoint.parent.parent)
        return checkpoint

    monkeypatch.setattr(trainer, "train_model", train)
    assert trainer.main([
        "--config", "configs/paraphrase_bart_hotels.yaml",
        "--output-dir", str(checkpoint.parent.parent),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["checkpoint"] == str(checkpoint)


def test_custom_root_keeps_preflight_read_only_and_reuses_training(pair, monkeypatch, tmp_path):
    config, baseline, _ = pair
    artifact_root = tmp_path / "external-artifacts"
    experiment = artifact_root / "experiments" / "paraphrase_bart_hotels_seed42"
    best = "checkpoints/checkpoint-epoch-001"
    args = ["--baseline-root", str(baseline.parent), "--output-root", str(artifact_root)]

    stages = []

    def stage(module, *arguments):
        options = dict(zip(arguments[::2], arguments[1::2]))
        stages.append(module)
        if module == "train":
            assert options["--config"] == config["_config_path"]
            output = options["--output-dir"]
            assert output == experiment
            _write(output / "metadata.json", {"checkpoint": best})
            _write(output / "training_summary.json", {"best_checkpoint": best, "epochs_completed": 20})
            _write(output / "best_checkpoint.json", {"path": best})
            (output / "config.yaml").write_bytes(config["_config_path"].read_bytes())
            _write(output / best / "model.safetensors", "weights")
        elif module == "evaluate":
            assert options["--checkpoint"] == experiment
        elif module == "compare":
            assert options["--candidate-experiment"] == experiment
            assert options["--output-dir"] == artifact_root / "comparisons/seed42"

    monkeypatch.setattr(runner, "_ensure_prepared", lambda *args: None)
    monkeypatch.setattr(runner, "_run", stage)
    runner.main([*args, "--check-only"])
    assert stages == []
    assert not artifact_root.exists()

    runner.main(args)
    runner.main(args)
    assert stages == ["train", "evaluate", "compare", "evaluate", "compare"]
    assert not config["paths"]["output_dir"].exists()


def test_different_output_roots_share_the_prepared_data_lock(pair, monkeypatch, tmp_path):
    from filelock import FileLock, Timeout

    config, baseline, _ = pair
    prepared_root = config["paths"]["processed_data"]
    prepared_root.mkdir(parents=True)
    lock = prepared_root / ".bart_hotels.lock"
    monkeypatch.setattr(runner, "_ensure_prepared", lambda *args: pytest.fail("Shared data was accessed"))
    with FileLock(str(lock), timeout=0):
        for root in (tmp_path / "first", tmp_path / "second"):
            with pytest.raises(Timeout):
                runner.main(["--baseline-root", str(baseline.parent), "--output-root", str(root)])
