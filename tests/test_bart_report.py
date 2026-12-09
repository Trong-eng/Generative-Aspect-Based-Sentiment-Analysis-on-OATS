import json
from dataclasses import replace

import pytest

from experiments import bart_report


@pytest.fixture
def comparisons(tmp_path):
    for domain, sample_count in (("hotels", 980), ("coursera", 899), ("amazon_ff", 920)):
        for method in ("gas", "paraphrase"):
            path = tmp_path / f"{domain}_{method}_t5-base_vs_facebook-bart-base.json"
            path.write_text(json.dumps({
                "comparison": path.stem,
                "compatibility": {
                    "domain": domain, "seed": 42, "split_mode": "provided_split",
                    "evaluation_split": "test", "split_fingerprint": "a" * 64,
                },
                "sample_counts": {"test": sample_count},
                "models": [
                    {"role": "baseline", "model_type": method, "model_backbone": "t5-base",
                     "precision": 0.4, "recall": 0.25, "exact_match_f1": 0.3076923076923077},
                    {"role": "candidate", "model_type": method, "model_backbone": "facebook/bart-base",
                     "precision": 0.45, "recall": 0.25, "exact_match_f1": 0.32142857142857145},
                ],
                "exact_match_f1_delta": 0.013736263736263743,
            }), encoding="utf-8")
    return tmp_path


def test_tables_use_signed_delta_before_rounding(comparisons):
    rows = bart_report.read_pairs(comparisons)
    assert [(row.domain, row.method) for row in rows] == [
        ("hotels", "gas"), ("coursera", "gas"), ("amazon_ff", "gas"),
        ("hotels", "paraphrase"), ("coursera", "paraphrase"), ("amazon_ff", "paraphrase"),
    ]
    markdown = bart_report.markdown_table(rows, "results")
    assert "38.88" not in markdown
    assert "| Hotels | GAS | 980 | 40.00 | 25.00 | 30.77 | 45.00 | 25.00 | 32.14 | +1.37 |" in markdown
    assert "results/hotels_gas_t5-base_vs_facebook-bart-base.json" in markdown
    latex = bart_report.latex_rows(rows)
    assert r"Hotels & GAS & 980 & 40.00 & 25.00 & 30.77 & 45.00 & 25.00 & 32.14 & +1.37 \\" in latex


def test_rejects_missing_or_wrong_test_comparison(comparisons):
    path = comparisons / "hotels_gas_t5-base_vs_facebook-bart-base.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["compatibility"]["evaluation_split"] = "dev"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="test"):
        bart_report.read_pairs(comparisons)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="hotels_gas"):
        bart_report.read_pairs(comparisons)


def test_rejects_mismatched_same_domain_fingerprints_and_delta(comparisons):
    path = comparisons / "hotels_paraphrase_t5-base_vs_facebook-bart-base.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["compatibility"]["split_fingerprint"] = "b" * 64
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        bart_report.read_pairs(comparisons)
    data["compatibility"]["split_fingerprint"] = "a" * 64
    data["exact_match_f1_delta"] = -0.5
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="delta"):
        bart_report.read_pairs(comparisons)


def test_narrative_reports_wins_losses_ties_and_reversal(comparisons):
    rows = bart_report.read_pairs(comparisons)
    rows[3] = replace(rows[3], bart=(0.25, 0.25, 0.25))
    rows[4] = replace(rows[4], bart=rows[4].t5)
    abstract, discussion = bart_report.findings(rows)
    assert "BART-base led in 4 of 6 pairs" in abstract
    assert "T5-base led in 1" in abstract
    assert "1 tied" in abstract
    assert r"Hotels, GAS: BART-base led by 1.37 F1 points (32.14\% versus 30.77\%)" in discussion
    assert "Hotels reversed the backbone ordering" in discussion
    assert "Coursera had a tie in one formulation" in discussion
    assert "Amazon Fine Foods favored BART-base in both formulations" in discussion


def test_markdown_report_identifies_checkpoints_and_source_metrics(comparisons):
    rows = bart_report.read_pairs(comparisons)
    report = bart_report.execution_report(
        rows,
        gpu="NVIDIA GeForce RTX 4060 Ti",
        bart_commit="f7d4e95",
        t5_commit="8a6e20c",
        artifact_root="E:/models/OATS_BART_seed42/artifacts",
        best_epochs={(row.domain, row.method): 4 for row in rows},
    )
    assert "NVIDIA GeForce RTX 4060 Ti" in report
    assert "f7d4e95" in report and "8a6e20c" in report
    assert "epoch 4" in report
    assert "+1.37" in report
    assert "E:/models/OATS_BART_seed42/artifacts" in report
    assert "results/bart_vs_t5_seed42/hotels_gas_t5-base_vs_facebook-bart-base.json" in report


def test_provenance_requires_matching_complete_checkpoints(comparisons):
    rows = bart_report.read_pairs(comparisons)
    bart, t5 = comparisons / "bart", comparisons / "t5"
    for row in rows:
        for root, backbone, commit in (
            (bart, "bart", "a" * 40),
            (t5, "t5", "b" * 40),
        ):
            run = root / f"{row.method}_{backbone}_{row.domain}_seed42"
            run.mkdir(parents=True)
            (run / "metadata.json").write_text(json.dumps({"git_commit": commit}), encoding="utf-8")
            if backbone == "bart":
                best = "checkpoints/checkpoint-epoch-004"
                (run / "best_checkpoint.json").write_text(json.dumps({
                    "epoch": 4, "path": best,
                }), encoding="utf-8")
                (run / "training_summary.json").write_text(json.dumps({
                    "epochs_completed": 20, "best_checkpoint": best,
                }), encoding="utf-8")
    bart_commit, t5_commit, epochs = bart_report.read_provenance(rows, bart, t5)
    assert (bart_commit, t5_commit) == ("a" * 40, "b" * 40)
    assert epochs["hotels", "gas"] == 4
    (bart / "gas_bart_hotels_seed42/training_summary.json").write_text(
        json.dumps({"epochs_completed": 19}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="20 epochs"):
        bart_report.read_provenance(rows, bart, t5)
