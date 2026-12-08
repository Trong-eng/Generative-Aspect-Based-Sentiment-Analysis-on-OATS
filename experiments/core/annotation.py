"""Apply reviewed label changes to one domain's frozen training partition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from capstone.data.paths import DOMAINS
from capstone.evaluation.normalization import normalize_quadruple


def snapshot_corrections(path: Path, output: Path) -> Path:
    """Freeze the manifest before loading training examples."""
    payload = path.read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "corrections.json"
    try:
        with snapshot.open("xb") as destination:
            destination.write(payload)
    except FileExistsError:
        if snapshot.read_bytes() != payload:
            raise ValueError(f"Run directory already has a different correction manifest: {output}") from None
    return snapshot


def apply_corrections(rows: list[dict], path: str | Path, *, domain: str = "coursera") -> list[dict]:
    """Validate and apply corrections to the complete, ordered training partition."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported correction domain: {domain}")
    scope = {"domain": domain, "split": "clean_split", "split_seed": 42, "partition": "train"}
    if not isinstance(manifest, dict) or any(
        manifest.get(key) != value for key, value in scope.items()
    ):
        raise ValueError(f"Corrections must target the seed-42 {domain} clean_split training partition")

    canonical_rows = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical_rows.encode("utf-8")).hexdigest()
    if digest != manifest.get("train_rows_sha256"):
        raise ValueError("Rows do not match the training partition recorded in the corrections manifest")

    rows_by_id = {(row["review_id"], row["sentence_id"]): row for row in rows}
    if len(rows_by_id) != len(rows):
        raise ValueError("Training rows must have unique review and sentence ID pairs")
    corrections = manifest.get("corrections")
    if not isinstance(corrections, list) or not corrections:
        raise ValueError("Corrections manifest requires a nonempty corrections list")

    corrected_rows = {}
    for correction in corrections:
        if not isinstance(correction, dict) or not all(
            isinstance(correction.get(field), str) for field in ("review_id", "sentence_id", "text")
        ):
            raise ValueError("A correction requires string review_id, sentence_id, and text fields")

        row_id = (correction["review_id"], correction["sentence_id"])
        if row_id in corrected_rows:
            raise ValueError(f"Duplicate correction for training row {row_id}")
        row = rows_by_id.get(row_id)
        if row is None:
            raise ValueError(f"Correction references unknown training row {row_id}")
        if (
            correction["text"] != row["text"]
            or correction.get("expected_quadruples") != row["quadruples"]
        ):
            raise ValueError(f"Training row {row_id} source text or quadruples differ from the manifest")

        quadruples = correction.get("corrected_quadruples")
        if not isinstance(quadruples, list) or quadruples == row["quadruples"]:
            raise ValueError(f"Correction for training row {row_id} must change the quadruple list")
        sentence = f" {' '.join(row['text'].casefold().split())} "
        for quadruple in quadruples:
            normalized = normalize_quadruple(quadruple)
            if normalized is None or normalized.to_dict() != quadruple:
                raise ValueError(f"Correction for training row {row_id} contains a noncanonical quadruple")
            for span in (normalized.target, normalized.opinion):
                if span != "NULL" and f" {span} " not in sentence:
                    raise ValueError(f"Correction for training row {row_id} span is missing: {span!r}")

        corrected_rows[row_id] = {**row, "quadruples": quadruples}

    return [corrected_rows.get((row["review_id"], row["sentence_id"]), row) for row in rows]
