"""Evaluate a frozen single-domain pair on the complete review-level OATS test split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from capstone.data.paths import DOMAINS
from capstone.data.serialization import sha256_file
from capstone.evaluation import evaluate_records
from experiments.core.annotation import apply_corrections
from experiments.core.run import MAX_INPUT, evaluate_arm, write_json, write_jsonl
from experiments.core.verify import aggregate_f1, grouped_counts, identity, normalized_text, reference_split


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def arm_provenance(path, arm, domain, train, final_rows, source_hash, legacy_baseline_hash=None):
    meta = read_json(path / "metadata.json")
    fingerprints = meta["source_fingerprints"]
    if (meta["arm"] != arm or set(fingerprints) != {domain} or fingerprints[domain]["sha256"] != source_hash
            or meta["seed"] != 42 or meta["split_mode"] != "clean_split"):
        raise ValueError(f"Wrong arm, source, or split for {path}")
    if meta["input_prefixes"] != {domain: f"{domain}: "} or meta["max_input_tokens"] != MAX_INPUT or meta["num_beams"] != 1:
        raise ValueError(f"Checkpoint expects different input formatting or decoding: {path}")
    order_path = path / "train_order.jsonl"
    if sha256_file(order_path) != meta["train_order_sha256"]:
        raise ValueError(f"Training schedule hash mismatch: {path}")
    schedule = [json.loads(line) for line in order_path.read_text(encoding="utf-8").splitlines()]
    ordered_ids = [identity(row) for row in schedule]
    if (any(row["domain"] != domain for row in schedule)
            or len(schedule) != meta["steps"] * meta["batch_size"]):
        raise ValueError(f"Invalid domain or training budget: {path}")
    learned_rows = train
    if arm == "corrected":
        snapshot = path.parent / "corrections.json"
        if sha256_file(snapshot) != meta["correction_manifest_sha256"]:
            raise ValueError(f"Training manifest hash mismatch: {path}")
        learned_rows = apply_corrections(train, snapshot, domain=domain)
        if learned_rows != final_rows:
            raise ValueError(f"Checkpoint was trained on different corrections: {path}")
        changed = sum(a["quadruples"] != b["quadruples"] for a, b in zip(train, final_rows, strict=True))
        if meta["corrected_training_sentences_applied"] != changed:
            raise ValueError(f"Checkpoint training log has a different number of edits: {path}")
    if arm == "baseline" and meta["corrected_training_sentences_applied"] != 0:
        raise ValueError(f"Baseline received corrected labels: {path}")
    train_by_id = {identity(row): row for row in learned_rows}
    if not set(ordered_ids) <= train_by_id.keys():
        raise ValueError(f"Training schedule includes non-train rows: {path}")
    checkpoint_hash = sha256_file(path / "checkpoint" / "model.safetensors")
    expected_hash = meta.get("checkpoint_sha256")
    if expected_hash is None and arm == "baseline":
        expected_hash = legacy_baseline_hash
    if checkpoint_hash != expected_hash:
        raise ValueError(f"Checkpoint weights hash mismatch: {path}")
    return meta, ordered_ids, {
        "checkpoint_sha256": checkpoint_hash, "train_order_sha256": meta["train_order_sha256"],
        "train_examples_sha256": digest([train_by_id[key] for key in ordered_ids]),
        "train_manifest_sha256": meta["correction_manifest_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=DOMAINS)
    parser.add_argument("--baseline", required=True, type=Path, help="baseline arm directory")
    parser.add_argument("--corrected", required=True, type=Path, help="corrected arm directory")
    parser.add_argument("--corrections", required=True, type=Path, help="frozen final train manifest")
    parser.add_argument("--legacy-baseline-sha256", help="pinned hash for an archived baseline missing this field")
    parser.add_argument("--output", required=True, type=Path, help="new directory for paired test outputs")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    args = parser.parse_args()

    splits, source_hash = reference_split(args.domain, seed=42)
    train = [s.to_dict() for review in splits["train"] for s in review.sentences]
    final_rows = apply_corrections(train, args.corrections, domain=args.domain)
    edits = {identity(a) for a, b in zip(train, final_rows, strict=True) if a["quadruples"] != b["quadruples"]}
    settings = ("seed", "base_sha256", "base_revision", "steps", "batch_size", "learning_rate", "optimizer",
                "weight_decay", "max_grad_norm", "max_input_tokens", "max_label_tokens", "max_new_tokens",
                "num_beams", "dev_batch_size", "training_aspect_inventory", "device", "sentiment_mode",
                "dataset_version", "torch_version", "transformers_version", "input_prefixes")
    paths = {"baseline": args.baseline, "corrected": args.corrected}
    provenance = {}
    for arm, path in paths.items():
        meta, ids, provenance[arm] = arm_provenance(path, arm, args.domain, train, final_rows, source_hash,
                                                   args.legacy_baseline_sha256)
        if not edits.issubset(ids):
            raise ValueError(f"Training schedule omits final edits: {path}")
        if arm == "baseline":
            shared_ids, shared_settings = ids, {key: meta[key] for key in settings}
        elif ids != shared_ids or any(meta[key] != shared_settings[key] for key in settings):
            raise ValueError("Training order or settings differ across arms")
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if sha256_file(args.baseline / "checkpoint" / filename) != sha256_file(args.corrected / "checkpoint" / filename):
            raise ValueError(f"Checkpoints disagree on {filename}")

    test = [s.to_dict() for review in splits["test"] for s in review.sentences]
    reviews = sorted({row["review_id"] for row in test})
    args.max_new_tokens = shared_settings["max_new_tokens"]
    args.dev_batch_size = shared_settings["dev_batch_size"]
    device = torch.device(args.device)
    known_aspects = set(shared_settings["training_aspect_inventory"])
    args.output.mkdir(parents=True, exist_ok=False)
    counts, arms = {}, {}
    edited_texts = {normalized_text(row["text"]) for row in final_rows if identity(row) in edits}
    for arm, path in paths.items():
        checkpoint = path / "checkpoint"
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to(device)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        rows, hit_cap, _ = evaluate_arm(args, arm, model, tokenizer, test, known_aspects, device, split_name="test")
        if any(identity(pred) != identity(ref) or pred["gold_quadruples"] != ref["quadruples"]
               or pred["text"] != ref["text"] for pred, ref in zip(rows, test, strict=True)):
            raise ValueError("Scored rows do not match the source test split")
        metrics, diagnostic, _ = evaluate_records(rows, known_aspects=known_aspects)
        counts[arm] = grouped_counts(rows, reviews)
        pred_path = args.output / f"{arm}_predictions.jsonl"
        write_jsonl(pred_path, rows)
        filtered = [r for r in rows if normalized_text(r["text"]) not in edited_texts]
        arms[arm] = {**metrics, **provenance[arm], "predictions_sha256": sha256_file(pred_path),
                     "empty_gold_fp": diagnostic["by_quadruple_count"]["0"]["fp"],
                     "aspect_sentiment_f1": diagnostic["relaxed"]["aspect_sentiment"]["f1"],
                     "generation_without_eos_at_cap": hit_cap,
                     "f1_excluding_edited_train_texts": evaluate_records(filtered)[0]["f1"]}
        write_json(args.output / f"{arm}_diagnostics.json", diagnostic)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    samples = np.random.default_rng(42).integers(len(reviews), size=(4000, len(reviews)))
    bootstrap = {k: aggregate_f1(v[samples].sum(axis=1)) for k, v in counts.items()}
    result = {
        "domain": args.domain, "split": "clean_split/test", "test_reviews": len(reviews), "test_rows": len(test),
        "test_gold_sha256": digest(test), "source_sha256": source_hash,
        "frozen_manifest_sha256": sha256_file(args.corrections), "corrected_train_rows": len(edits),
        "train_schedule_ids_sha256": digest(shared_ids), "train_schedule_length": len(shared_ids),
        "test_rows_matching_edited_train_texts": len(test) - len(filtered),
        "settings": shared_settings, "evaluation_device": str(device), "arms": arms,
        "corrected_minus_baseline": {k: arms["corrected"][k] - arms["baseline"][k]
                                    for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
        "paired_review_bootstrap_delta_f1_95pct": np.quantile(
            bootstrap["corrected"] - bootstrap["baseline"], [0.025, 0.975]).tolist(),
    }
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result["corrected_minus_baseline"]), flush=True)


if __name__ == "__main__":
    main()
