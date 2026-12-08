"""Independently verify pilot predictions and compare them by resampling reviews."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from capstone.data.cleaning import clean_dataset
from capstone.data.parser import parse_oats_xml
from capstone.data.paths import resolve_domain_paths
from capstone.data.serialization import sha256_file
from capstone.data.splitting import split_reviews
from capstone.evaluation.metrics import evaluate_quadruples, evaluate_records


METRIC_NAMES = ("tp", "fp", "fn")
SHARED_SETTINGS = (
    "seed", "split", "split_mode", "base_sha256", "learning_rate", "steps",
    "batch_size", "max_input_tokens", "max_label_tokens", "max_new_tokens",
    "num_beams", "correction_manifest_sha256",
)
ARMS = {"A": "baseline", "B": "corrected", "C": "span"}


def identity(row):
    return row['review_id'], row['sentence_id']


def official_dev_rows():
    parsed = parse_oats_xml(resolve_domain_paths('coursera').xml_path)
    reviews = clean_dataset(split_reviews(parsed.reviews, seed=42)['dev']).reviews
    return {identity(s.to_dict()): s.to_dict() for review in reviews for s in review.sentences}


def score(rows):
    metrics, diagnostic, _ = evaluate_records(rows)
    return {
        **metrics,
        'aspect_sentiment_f1': diagnostic['relaxed']['aspect_sentiment']['f1'],
        'empty_gold_fp': diagnostic['by_quadruple_count']['0']['fp'],
    }


def grouped_counts(rows, reviews):
    counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for row in rows:
        exact = evaluate_quadruples(row['gold_quadruples'], row['predicted_quadruples'])
        counts[row['review_id']] += tuple(exact[key] for key in METRIC_NAMES)
    return np.stack([counts[review_id] for review_id in reviews])


def aggregate_f1(totals):
    tp, fp, fn = totals.T
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)


def normalized_text(text):
    return " ".join(text.casefold().split())


def grounded(row):
    sentence = f" {normalized_text(row['text'])} "
    return {
        **row,
        'predicted_quadruples': [
            quad for quad in row['predicted_quadruples']
            if all(quad[field] == 'NULL' or f" {quad[field]} " in sentence for field in ('target', 'opinion'))
        ],
    }


def verify_training_orders(run):
    metadata_by_arm = {}
    orders = {}
    arms = dict(ARMS)
    if (run / "pooled").is_dir():
        arms["D"] = "pooled"  # Retired arm in the December 2026 pilot.
    for name, arm in arms.items():
        directory = run / arm
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["arm"] == arm
        metadata_by_arm[name] = metadata
        order_path = directory / "train_order.jsonl"
        assert sha256_file(order_path) == metadata["train_order_sha256"], arm
        orders[name] = [json.loads(line) for line in order_path.read_text(encoding="utf-8").splitlines()]
        assert len(orders[name]) == metadata["steps"] * metadata["batch_size"], arm
        assert sha256_file(directory / "predictions.jsonl") == metadata["predictions_sha256"], arm
    baseline = metadata_by_arm["A"]
    for name, metadata in metadata_by_arm.items():
        assert all(metadata[field] == baseline[field] for field in SHARED_SETTINGS), name
    assert orders["A"] == orders["B"] == orders["C"]
    assert all(row["domain"] == "coursera" for row in orders["A"])
    if "D" in orders:
        pooled_coursera = [row for row in orders["D"] if row["domain"] == "coursera"]
        assert pooled_coursera == orders["A"][:len(pooled_coursera)]
    return metadata_by_arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="experiment directory containing baseline, corrected and span")
    parser.add_argument("--corrections", type=Path, help="manifest override for an older experiment directory")
    args = parser.parse_args()
    metadata = verify_training_orders(args.run)
    official = official_dev_rows()
    assert len(official) == 916
    model_rows = {}
    for name, run_metadata in metadata.items():
        path = args.run / run_metadata["arm"] / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == len(official)
        assert set(map(identity, rows)) == official.keys()
        for row in rows:
            ref = official[identity(row)]
            assert row['gold_quadruples'] == ref['quadruples'] and row['text'] == ref['text']
        saved_metrics = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
        recomputed = score(rows)
        assert all(recomputed[key] == saved_metrics[key] for key in (*METRIC_NAMES, "f1"))
        model_rows[name] = rows
    model_rows['A+source-filter'] = [grounded(row) for row in model_rows['A']]

    reviews = sorted({key[0] for key in official})
    rng = np.random.default_rng(42)
    samples = rng.integers(len(reviews), size=(4000, len(reviews)))
    baseline_bootstrap = aggregate_f1(grouped_counts(model_rows['A'], reviews)[samples].sum(axis=1))
    result = {}
    for name, rows in model_rows.items():
        metrics = score(rows)
        bootstrap = aggregate_f1(grouped_counts(rows, reviews)[samples].sum(axis=1))
        interval = np.quantile(bootstrap - baseline_bootstrap, [0.025, 0.975])
        result[name] = {**metrics, 'paired_dev_review_bootstrap_delta_f1_95pct': interval.tolist()}
    manifest = args.corrections or args.run / "corrections.json"
    assert sha256_file(manifest) == metadata["B"]["correction_manifest_sha256"]
    corrections = json.loads(manifest.read_text(encoding="utf-8"))["corrections"]
    edited_texts = {normalized_text(entry["text"]) for entry in corrections}
    dev_without_matches = {
        key for key, row in official.items() if normalized_text(row["text"]) not in edited_texts
    }
    sensitivity = {
        name: score([row for row in rows if identity(row) in dev_without_matches])
        for name, rows in model_rows.items()
    }
    print(json.dumps({
        "dev_rows": len(official), "dev_reviews": len(reviews), "conditions": result,
        "run_metadata": {
            name: {k: m[k] for k in ("steps", "train_examples_seen_by_domain", "training_seconds",
                                     "evaluation_seconds", "generation_without_eos_at_cap")}
            for name, m in metadata.items()
        },
        "sensitivity_excluding_dev_texts_matching_corrected_train_rows": {
            "removed_rows": len(official) - len(dev_without_matches),
            "conditions": sensitivity,
        },
    }, indent=2))


if __name__ == '__main__':
    main()
