import hashlib
import json

import pytest

from experiments.core.annotation import apply_corrections


@pytest.fixture
def proposed_correction(tmp_path):
    row = {
        "review_id": "1",
        "sentence_id": "1: 0",
        "text": "Great course !",
        "quadruples": [],
    }
    quadruple = {
        "target": "course",
        "aspect": "course general",
        "opinion": "great",
        "sentiment": "positive",
    }
    rows = [row]
    payload = {
        "domain": "coursera",
        "split": "clean_split",
        "split_seed": 42,
        "partition": "train",
        "train_rows_sha256": hashlib.sha256(
            json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "corrections": [
            {
                "review_id": row["review_id"],
                "sentence_id": row["sentence_id"],
                "text": row["text"],
                "expected_quadruples": [],
                "corrected_quadruples": [quadruple],
            }
        ],
    }
    manifest = tmp_path / "corrections.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return rows, quadruple, payload, manifest


def test_applies_correction_to_a_copy(proposed_correction):
    rows, quadruple, _, manifest = proposed_correction

    assert apply_corrections(rows, manifest) == [{**rows[0], "quadruples": [quadruple]}]
    assert rows[0]["quadruples"] == []


def test_rejects_rows_outside_the_reviewed_partition(proposed_correction):
    rows, _, _, manifest = proposed_correction
    altered = [{**rows[0], "review_id": "2"}]

    with pytest.raises(ValueError, match="training partition"):
        apply_corrections(altered, manifest)


@pytest.mark.parametrize("domain", ["amazon_ff", "hotels"])
def test_domain_specific_manifest_is_locked_to_requested_domain(proposed_correction, domain):
    rows, quadruple, payload, manifest = proposed_correction
    payload["domain"] = domain
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="coursera clean_split training partition"):
        apply_corrections(rows, manifest)
    assert apply_corrections(rows, manifest, domain=domain)[0]["quadruples"] == [quadruple]
    with pytest.raises(ValueError, match="Rows do not match"):
        apply_corrections([], manifest, domain=domain)


def test_checks_manifest_sentence_text_against_source(proposed_correction):
    rows, _, payload, manifest = proposed_correction
    payload["corrections"][0]["text"] = "Bad course !"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="source text or quadruples differ"):
        apply_corrections(rows, manifest)


def test_rejects_corrected_span_missing_from_sentence(proposed_correction):
    rows, quadruple, payload, manifest = proposed_correction
    quadruple["opinion"] = "excellent"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="span is missing"):
        apply_corrections(rows, manifest)


def test_snapshots_correction_bytes_and_rejects_different_manifest_for_same_run(tmp_path):
    from experiments.core.annotation import snapshot_corrections

    source = tmp_path / "source.json"
    source.write_bytes(b'{"version": 1}\n')
    run = tmp_path / "run"
    snapshot = snapshot_corrections(source, run)
    assert snapshot.read_bytes() == source.read_bytes()
    assert snapshot_corrections(source, run) == snapshot

    source.write_bytes(b'{"version": 2}\n')
    with pytest.raises(ValueError, match="already has a different correction manifest"):
        snapshot_corrections(source, run)
    assert snapshot.read_bytes() == b'{"version": 1}\n'
