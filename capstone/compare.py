"""Compare compatible OATS formulation or backbone experiments."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from capstone.config import load_config, to_serializable_config


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _require_equal(left: Any, right: Any, name: str) -> None:
    if left != right:
        raise ValueError(f"Experiments are not comparable: {name} differs ({left!r} != {right!r})")


def _fingerprint_map(
    metadata: dict[str, Any],
    key: str,
    *,
    label: str,
    required_splits: tuple[str, ...] = (),
) -> dict[str, str]:
    value = metadata.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} metadata is missing {key}")
    result = {str(name): fingerprint for name, fingerprint in value.items()}
    missing = [name for name in required_splits if name not in result]
    if missing:
        raise ValueError(f"{label} {key} is missing: {', '.join(missing)}")
    for name, fingerprint in result.items():
        if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint) is None:
            raise ValueError(f"{label} {key}[{name!r}] is not a SHA-256 fingerprint")
        result[name] = fingerprint.lower()
    if key == "source_fingerprints" and not result:
        raise ValueError(f"{label} metadata has no source_fingerprints")
    return result


def _evaluation_split_fingerprint(
    run: dict[str, Any],
    prepared_fingerprints: dict[str, str],
    *,
    label: str,
) -> str:
    split = run.get("split")
    if split != "test":
        raise ValueError(f"{label} comparison evaluation must use the test split")
    fingerprint = run.get("split_fingerprint")
    if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint) is None:
        raise ValueError(f"{label} evaluation split fingerprint is missing or invalid")
    fingerprint = fingerprint.lower()
    if fingerprint != prepared_fingerprints["test"]:
        raise ValueError(
            f"{label} evaluation split fingerprint does not match prepared split fingerprint for test"
        )
    return fingerprint


def _aspect_inventory(metadata: dict[str, Any], *, label: str) -> list[str]:
    value = metadata.get("aspect_inventory")
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(aspect, str) or not aspect.strip() for aspect in value)
    ):
        raise ValueError(f"{label} metadata is missing a valid non-empty aspect_inventory")
    return sorted(set(value))


def _model_result(
    config: dict[str, Any], metadata: dict[str, Any], run: dict[str, Any], metrics: dict[str, Any],
) -> dict[str, Any]:
    model = config["model"]
    formulation = {"gas": "GAS", "paraphrase": "Paraphrase"}[model["type"]]
    backbone = model["model_name"]
    display_name = {"t5-base": "T5", "facebook/bart-base": "BART"}.get(backbone, backbone)
    return {
        "model": f"{formulation}-{display_name}",
        "model_type": model["type"],
        "model_backbone": backbone,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "exact_match_f1": metrics["f1"],
        "invalid_generations": run.get("invalid_generation_count", 0),
        "seed": metadata["seed"],
        "configuration": to_serializable_config(config),
        "checkpoint": run["checkpoint"],
    }


def compare_experiments(
    gas_experiment: str | Path,
    paraphrase_experiment: str | Path,
    output_dir: str | Path = "artifacts/comparisons",
) -> Path:
    return _compare_pair(gas_experiment, paraphrase_experiment, output_dir, backbones=False)


def compare_backbones(
    baseline_experiment: str | Path,
    candidate_experiment: str | Path,
    output_dir: str | Path = "artifacts/comparisons",
) -> Path:
    """Compare two backbones with the same target formulation. Delta is candidate minus baseline."""
    return _compare_pair(baseline_experiment, candidate_experiment, output_dir, backbones=True)


def _compare_pair(
    baseline_experiment: str | Path,
    candidate_experiment: str | Path,
    output_dir: str | Path,
    *,
    backbones: bool,
) -> Path:
    baseline_root = Path(baseline_experiment).expanduser().resolve()
    candidate_root = Path(candidate_experiment).expanduser().resolve()
    baseline_config = load_config(baseline_root / "config.yaml")
    candidate_config = load_config(candidate_root / "config.yaml")
    baseline_metadata = _read_json(baseline_root / "metadata.json")
    candidate_metadata = _read_json(candidate_root / "metadata.json")
    baseline_run = _read_json(baseline_root / "evaluation" / "run_metadata.json")
    candidate_run = _read_json(candidate_root / "evaluation" / "run_metadata.json")
    baseline_metrics = _read_json(baseline_root / "evaluation" / "metrics.json")
    candidate_metrics = _read_json(candidate_root / "evaluation" / "metrics.json")

    baseline_label, candidate_label = ("Baseline", "Candidate") if backbones else ("GAS", "Paraphrase")
    baseline_model = baseline_config["model"]
    candidate_model = candidate_config["model"]
    if backbones:
        _require_equal(baseline_model["type"], candidate_model["type"], "model type")
        _require_equal(baseline_model.get("target_format"), candidate_model.get("target_format"), "target format")
        if baseline_model["model_name"] == candidate_model["model_name"]:
            raise ValueError("Backbone comparison requires two different model backbones")
    elif (baseline_model["type"], candidate_model["type"]) != ("gas", "paraphrase"):
        raise ValueError("Inputs must be one GAS and one Paraphrase experiment, in that order")

    baseline_aspects = _aspect_inventory(baseline_metadata, label=baseline_label)
    candidate_aspects = _aspect_inventory(candidate_metadata, label=candidate_label)
    _require_equal(baseline_aspects, candidate_aspects, "aspect_inventory")

    baseline_split_fingerprints = _fingerprint_map(
        baseline_metadata,
        "split_fingerprints",
        label=baseline_label,
        required_splits=("train", "dev", "test"),
    )
    candidate_split_fingerprints = _fingerprint_map(
        candidate_metadata,
        "split_fingerprints",
        label=candidate_label,
        required_splits=("train", "dev", "test"),
    )
    _require_equal(
        baseline_split_fingerprints,
        candidate_split_fingerprints,
        "split_fingerprints (full train/dev/test split fingerprint mapping)",
    )
    baseline_source_fingerprints = _fingerprint_map(
        baseline_metadata,
        "source_fingerprints",
        label=baseline_label,
    )
    candidate_source_fingerprints = _fingerprint_map(
        candidate_metadata,
        "source_fingerprints",
        label=candidate_label,
    )
    _require_equal(
        baseline_source_fingerprints,
        candidate_source_fingerprints,
        "source_fingerprints",
    )
    baseline_evaluation_fingerprint = _evaluation_split_fingerprint(
        baseline_run,
        baseline_split_fingerprints,
        label=baseline_label,
    )
    candidate_evaluation_fingerprint = _evaluation_split_fingerprint(
        candidate_run,
        candidate_split_fingerprints,
        label=candidate_label,
    )
    _require_equal(
        baseline_evaluation_fingerprint,
        candidate_evaluation_fingerprint,
        "evaluation split fingerprint",
    )
    required_pairs = (
        (baseline_metadata["domain"], candidate_metadata["domain"], "domain"),
        (baseline_metadata["split_mode"], candidate_metadata["split_mode"], "split_mode"),
        (baseline_metadata["dataset_version"], candidate_metadata["dataset_version"], "dataset_version"),
        (baseline_metadata["sentiment_mode"], candidate_metadata["sentiment_mode"], "sentiment_mode"),
        (baseline_metadata["seed"], candidate_metadata["seed"], "seed"),
        (baseline_metadata.get("cleaning_configuration", {}), candidate_metadata.get("cleaning_configuration", {}), "cleaning_configuration"),
        (baseline_run["split"], candidate_run["split"], "evaluation split"),
        (baseline_run["sample_count"], candidate_run["sample_count"], "evaluation sample count"),
        (baseline_metadata["train_samples"], candidate_metadata["train_samples"], "training sample count"),
        (baseline_metadata["validation_samples"], candidate_metadata["validation_samples"], "validation sample count"),
    )
    for left, right, name in required_pairs:
        _require_equal(left, right, name)

    # Compare the evaluated artifacts against the experiment snapshots as well
    # as against each other. This prevents stale evaluations from being
    # reported under a newer or otherwise mismatched config.
    for metadata, run, config, label in (
        (baseline_metadata, baseline_run, baseline_config, baseline_label),
        (candidate_metadata, candidate_run, candidate_config, candidate_label),
    ):
        for left, right, name in (
            (metadata.get("model_type"), config["model"]["type"], "experiment model type"),
            (metadata.get("model_backbone"), config["model"]["model_name"], "experiment backbone"),
            (
                metadata.get("tokenizer", metadata.get("tokenizer_name")),
                config["model"]["tokenizer_name"],
                "experiment tokenizer",
            ),
        ):
            _require_equal(left, right, f"{label} {name}")
        checks = (
            (run.get("model_type"), config["model"]["type"], "model type"),
            (run.get("model_backbone"), config["model"]["model_name"], "model backbone"),
            (run.get("tokenizer"), config["model"]["tokenizer_name"], "tokenizer"),
            (run.get("domain"), metadata["domain"], "domain"),
            (run.get("split_mode"), metadata["split_mode"], "split mode"),
            (run.get("dataset_version"), metadata["dataset_version"], "dataset version"),
            (run.get("sentiment_mode"), metadata["sentiment_mode"], "sentiment mode"),
            (run.get("seed"), metadata["seed"], "seed"),
        )
        for left, right, name in checks:
            _require_equal(left, right, f"{label} evaluation {name}")
        _require_equal(
            _aspect_inventory(run, label=f"{label} evaluation"),
            baseline_aspects,
            f"{label} evaluation aspect_inventory",
        )

        run_split_fingerprints = _fingerprint_map(
            run,
            "split_fingerprints",
            label=f"{label} evaluation",
            required_splits=("train", "dev", "test"),
        )
        _require_equal(
            run_split_fingerprints,
            baseline_split_fingerprints,
            f"{label} evaluation split_fingerprints",
        )
        dataset_identity = run.get("dataset_identity")
        if not isinstance(dataset_identity, Mapping):
            raise ValueError(f"{label} evaluation metadata is missing dataset_identity")
        expected_identity = {
            "domain": metadata["domain"],
            "dataset_version": metadata["dataset_version"],
            "split_mode": metadata["split_mode"],
            "sentiment_mode": metadata["sentiment_mode"],
            "seed": metadata["seed"],
            "cleaning_configuration": metadata.get("cleaning_configuration", {}),
            "split_fingerprints": baseline_split_fingerprints,
            "source_fingerprints": baseline_source_fingerprints,
        }
        _require_equal(dict(dataset_identity), expected_identity, f"{label} evaluation dataset_identity")

        evaluation_settings = run.get("evaluation_settings")
        if not isinstance(evaluation_settings, Mapping):
            raise ValueError(f"{label} evaluation metadata is missing evaluation_settings")
        _require_equal(
            evaluation_settings.get("sequence"),
            config.get("sequence"),
            f"{label} evaluation sequence settings",
        )
        _require_equal(
            evaluation_settings.get("generation"),
            config.get("generation"),
            f"{label} evaluation generation settings",
        )

    for section in ("training", "sequence", "generation"):
        _require_equal(
            baseline_config.get(section),
            candidate_config.get(section),
            f"{section} configuration",
        )

    domain = baseline_metadata["domain"]
    comparison_name = f"{domain}_gas_vs_paraphrase"
    if backbones:
        baseline_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", baseline_model["model_name"])
        candidate_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", candidate_model["model_name"])
        comparison_name = f"{domain}_{baseline_model['type']}_{baseline_slug}_vs_{candidate_slug}"
    result = {
        "comparison": comparison_name,
        "compatibility": {
            "domain": domain,
            "split_mode": baseline_metadata["split_mode"],
            "dataset_version": baseline_metadata["dataset_version"],
            "cleaning_configuration": baseline_metadata.get("cleaning_configuration", {}),
            "sentiment_mode": baseline_metadata["sentiment_mode"],
            "evaluation_split": baseline_run["split"],
            "split_fingerprint": baseline_evaluation_fingerprint,
            "split_fingerprints": baseline_split_fingerprints,
            "source_fingerprints": baseline_source_fingerprints,
            "seed": baseline_metadata["seed"],
        },
        "sample_counts": {
            "training": baseline_metadata["train_samples"],
            "validation": baseline_metadata["validation_samples"],
            "test": baseline_run["sample_count"] if baseline_run["split"] == "test" else None,
            "evaluation": baseline_run["sample_count"],
        },
        "models": [
            _model_result(baseline_config, baseline_metadata, baseline_run, baseline_metrics),
            _model_result(candidate_config, candidate_metadata, candidate_run, candidate_metrics),
        ],
    }
    if backbones:
        baseline_result, candidate_result = result["models"]
        baseline_result["role"] = "baseline"
        candidate_result["role"] = "candidate"
        result["exact_match_f1_delta"] = candidate_metrics["f1"] - baseline_metrics["f1"]
    destination_dir = Path(output_dir).expanduser()
    if not destination_dir.is_absolute():
        destination_dir = Path.cwd() / destination_dir
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{comparison_name}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare OATS formulations or two backbones of one formulation")
    first = parser.add_mutually_exclusive_group(required=True)
    first.add_argument("--gas-experiment", help="GAS artifact directory for a formulation comparison")
    first.add_argument("--baseline-experiment", help="Baseline artifact directory for a backbone comparison")
    second = parser.add_mutually_exclusive_group(required=True)
    second.add_argument("--paraphrase-experiment", help="Paraphrase artifact directory for a formulation comparison")
    second.add_argument("--candidate-experiment", help="Candidate artifact directory for a backbone comparison")
    parser.add_argument("--output-dir", default="artifacts/comparisons")
    args = parser.parse_args(argv)
    if args.gas_experiment and args.paraphrase_experiment:
        output = compare_experiments(args.gas_experiment, args.paraphrase_experiment, args.output_dir)
        summary = {"comparison": str(output)}
    elif args.baseline_experiment and args.candidate_experiment:
        output = compare_backbones(args.baseline_experiment, args.candidate_experiment, args.output_dir)
        report = _read_json(output)
        summary = {
            "comparison": str(output),
            "models": [
                {key: row[key] for key in ("role", "model", "precision", "recall", "exact_match_f1")}
                for row in report["models"]
            ],
            "exact_match_f1_delta": report["exact_match_f1_delta"],
        }
    else:
        parser.error(
            "Pair --gas-experiment with --paraphrase-experiment or "
            "--baseline-experiment with --candidate-experiment"
        )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
