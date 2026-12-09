"""Train BART on Thanh's CUDA machine and compare with archived seed-42 T5 runs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from capstone.config import load_config
from capstone.data.paths import DOMAINS, resolve_domain_paths
from capstone.data.serialization import sha256_file, validate_prepared_metadata
from capstone.models.base import resolve_checkpoint


ROOT = Path(__file__).resolve().parents[1]
FORMULATIONS = ("paraphrase", "gas")
PROTOCOL = ("dataset", "cleaning", "training", "sequence", "generation", "evaluation")
DEFAULT_BASELINE = Path("E:/models/OATS_seed42/artifacts/experiments")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _run(module, *arguments):
    subprocess.run([sys.executable, "-m", "capstone." + module, *map(str, arguments)],
                   cwd=ROOT, check=True)


def _require_gpu():
    import torch
    from transformers.utils.versions import require_version

    require_version("transformers>=4.40,<5.0", "Use the environment from requirements.txt.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate Thanh's CUDA-enabled PyTorch environment.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)


def _check_baseline(config, baseline):
    archived = load_config(baseline / "config.yaml")
    metadata = _read(baseline / "metadata.json")
    run = _read(baseline / "evaluation/run_metadata.json")
    metrics = _read(baseline / "evaluation/metrics.json")
    experiment = config["experiment"]
    domain = experiment["domain"]
    expected_model = dict(config["model"], model_name="t5-base", tokenizer_name="t5-base")
    if archived["model"] != expected_model or metadata["model_backbone"] != "t5-base":
        raise ValueError(f"Expected a matching T5-base baseline in {baseline}")
    for key in ("domain", "split_mode", "seed"):
        if not (archived["experiment"][key] == metadata[key] == run[key] == experiment[key]):
            raise ValueError(f"Baseline {key} differs from {config['_config_path']}: {baseline}")
    for section in PROTOCOL:
        if archived.get(section) != config.get(section):
            raise ValueError(f"Baseline {section} differs from {config['_config_path']}: {baseline}")
    if (run["split"] != "test" or run["model_backbone"] != "t5-base"
            or run["model_type"] != expected_model["type"]
            or run["split_fingerprints"] != metadata["split_fingerprints"]
            or run["split_fingerprint"] != metadata["split_fingerprints"]["test"]):
        raise ValueError(f"Invalid T5 test evaluation in {baseline}")
    if not all(isinstance(metrics.get(key), (int, float)) and 0 <= metrics[key] <= 1
               for key in ("precision", "recall", "f1")):
        raise ValueError(f"Missing or invalid T5 test scores in {baseline}")

    sources = resolve_domain_paths(domain, config["paths"]["raw_data"]).split_files
    expected = {f"provided_{split}_txt": sha256_file(path) for split, path in sources.items()}
    if expected != metadata["source_fingerprints"] or expected != run["dataset_identity"]["source_fingerprints"]:
        raise ValueError(f"Raw {domain} TXT bytes differ from the T5 archive; check submodule revision and line endings.")
    prepared = config["paths"]["processed_data"] / domain
    for split in sources:
        path = prepared / f"{split}.jsonl"
        if path.exists() and sha256_file(path) != metadata["split_fingerprints"][split]:
            raise ValueError(f"{path} differs from the T5 split. Move the other dataset before preparing this one.")
    return metadata["split_fingerprints"]


def _trained_checkpoint(config):
    root = config["paths"]["output_dir"]
    if not root.exists() or not any(root.iterdir()):
        return None
    required = ("config.yaml", "metadata.json", "best_checkpoint.json", "training_summary.json")
    if not all((root / name).is_file() for name in required):
        raise ValueError(f"Incomplete BART training at {root}. Move it aside before restarting training.")
    saved = load_config(root / "config.yaml")
    for section in ("experiment", "model", *PROTOCOL):
        if saved.get(section) != config.get(section):
            raise ValueError(f"Saved {section} differs at {root}; move the old experiment before retraining.")
    summary = _read(root / "training_summary.json")
    checkpoint = resolve_checkpoint(root).resolve()
    relative = checkpoint.relative_to(root).as_posix()
    if (summary["epochs_completed"] != config["training"]["epochs"]
            or relative != summary["best_checkpoint"] or relative != _read(root / "metadata.json")["checkpoint"]
            or not (checkpoint / "model.safetensors").is_file()):
        raise ValueError(f"Incomplete BART checkpoint at {root}. Move it aside before restarting training.")
    return checkpoint


def _ensure_prepared(config, split_hashes):
    experiment = config["experiment"]
    prepared = config["paths"]["processed_data"] / experiment["domain"]
    metadata_path = prepared / "metadata.json"
    missing = not metadata_path.is_file()
    for split, expected in split_hashes.items():
        path = prepared / f"{split}.jsonl"
        if not path.exists():
            missing = True
        elif sha256_file(path) != expected:
            raise ValueError(f"{path} differs from the archived T5 split. Move the other dataset before continuing.")
    source_paths = {} if missing else _read(metadata_path)["source_paths"]
    if missing or any(not Path(path).is_file() for path in source_paths.values()):
        _run("prepare_data", "--config", config["_config_path"])
    metadata = validate_prepared_metadata(
        prepared, domain=experiment["domain"], split_mode=experiment["split_mode"],
        sentiment_mode=config["dataset"]["sentiment_mode"], dataset_version=config["dataset"]["version"],
        seed=experiment["seed"], cleaning_configuration=config.get("cleaning"),
    )
    if metadata["split_fingerprints"] != split_hashes:
        raise ValueError(f"Prepared {prepared} differs from the archived T5 train/dev/test splits.")


def _run_pair(config, baseline, split_hashes, *, comparison_dir=None):
    _ensure_prepared(config, split_hashes)
    root = config["paths"]["output_dir"]
    if _trained_checkpoint(config) is None:
        _run("train", "--config", config["_config_path"], "--output-dir", root)
    # Evaluate even when reusing training, so scores come from the selected checkpoint and current evaluator.
    _run("evaluate", "--config", config["_config_path"], "--checkpoint", root, "--split", "test")
    _run("compare", "--baseline-experiment", baseline, "--candidate-experiment", root,
         "--output-dir", comparison_dir if comparison_dir is not None else ROOT / "artifacts/comparisons/seed42")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=(*DOMAINS, "all"), default="hotels")
    parser.add_argument("--formulation", choices=(*FORMULATIONS, "all"), default="paraphrase")
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE,
                        help="Directory containing the archived T5 experiment directories")
    parser.add_argument("--output-root", type=Path,
                        help="Store experiment outputs and comparisons under this artifact directory")
    parser.add_argument("--check-only", action="store_true", help="Check inputs and CUDA without writing files")
    args = parser.parse_args(argv)
    output_root = args.output_root.expanduser().resolve() if args.output_root is not None else None
    comparison_dir = output_root / "comparisons/seed42" if output_root is not None else None
    _require_gpu()
    pairs = []
    domains = DOMAINS if args.domain == "all" else (args.domain,)
    formulations = FORMULATIONS if args.formulation == "all" else (args.formulation,)
    for domain in domains:
        for formulation in formulations:
            config = load_config(ROOT / "configs" / f"{formulation}_bart_{domain}.yaml")
            if output_root is not None:
                config["paths"]["output_dir"] = output_root / "experiments" / config["paths"]["output_dir"].name
            baseline = args.baseline_root.expanduser().resolve() / f"{formulation}_t5_{domain}_seed42"
            split_hashes = _check_baseline(config, baseline)
            _trained_checkpoint(config)
            print(f"Ready: {formulation} / {domain} | baseline: {baseline}", flush=True)
            pairs.append((config, baseline, split_hashes))
    if not args.check_only:
        from filelock import FileLock

        for config, baseline, split_hashes in pairs:
            prepared_root = config["paths"]["processed_data"]
            prepared_root.mkdir(parents=True, exist_ok=True)
            # The same domain can share prepared data across distinct artifact roots.
            with FileLock(str(prepared_root / f".bart_{config['experiment']['domain']}.lock"), timeout=0):
                _run_pair(config, baseline, split_hashes, comparison_dir=comparison_dir)


if __name__ == "__main__":
    main()
