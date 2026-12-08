"""Train and compare controlled T5-small ASQP arms on one OATS domain."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from capstone.data.cleaning import clean_dataset
from capstone.data.parser import parse_oats_xml
from capstone.data.paths import DOMAINS, resolve_domain_paths
from capstone.data.serialization import sha256_file
from capstone.data.splitting import split_reviews
from capstone.evaluation import evaluate_records
from capstone.models.paraphrase import parse_paraphrase_generation, serialize_paraphrase
from capstone.training.seed import seed_everything
from capstone.types import Quadruple

ARMS = ("baseline", "corrected", "span")
SENTIMENT_MODE = "paper_compatible"
MAX_INPUT = 128
MAX_LABEL = 128
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = ROOT / "artifacts" / "core_experiments"


def arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=DOMAINS, default="coursera")
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        help="default: baseline and corrected, plus span for Coursera")
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACTS / "t5-small")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--train-order-from", type=Path,
                        help="replay a previous arm's train_order.jsonl, including rows whose edits were withdrawn")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dev-batch-size", type=int, default=32)
    parser.add_argument("--dev-limit", type=int, help="optional cap for smoke tests")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--span-loss-weight", type=float, default=0.2)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument(
        "--without-corrections", action="store_true",
        help="use unenriched training order for a smoke test without the correction manifest",
    )
    args = parser.parse_args(argv)
    if args.arms is None:
        args.arms = ARMS if args.domain == "coursera" else ("baseline", "corrected")
    if args.output is None:
        args.output = DEFAULT_ARTIFACTS / ("pilot" if args.domain == "coursera" else f"pilot_{args.domain}")
    if args.corrections is None:
        args.corrections = Path(__file__).with_name(f"{args.domain}_train_corrections.json")
    for key in ("steps", "batch_size", "dev_batch_size", "max_new_tokens"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.dev_limit is not None and args.dev_limit < 1:
        parser.error("--dev-limit must be positive")
    if args.without_corrections and "corrected" in args.arms:
        parser.error("--without-corrections excludes the corrected arm")
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must contain distinct names")
    return args


def load_domain(domain, raw_root, seed):
    path = resolve_domain_paths(domain, raw_root).xml_path
    parsed = parse_oats_xml(path)
    cleaned = clean_dataset(parsed.reviews, sentiment_mode=SENTIMENT_MODE, source_issues=parsed.issues)
    split = split_reviews(cleaned.reviews, seed=seed)
    train = [row.to_dict() for review in split["train"] for row in review.sentences]
    dev = [row.to_dict() for review in split["dev"] for row in review.sentences]
    return train, dev, {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                        "sha256": sha256_file(path)}


def row_order(size, count, seed, *, required=()):
    """Shuffle without replacement per epoch and force required rows into the prefix once."""
    rng = random.Random(seed)
    if not size:
        raise ValueError("training partition is empty")
    unique_required = sorted(set(required))
    # The pilot placed audited rows in the first half. Expand that window for small budgets.
    guaranteed = min(size, count, max((count + 1) // 2, len(unique_required)))
    if len(unique_required) > guaranteed or any(not 0 <= index < size for index in unique_required):
        raise ValueError("Cannot include every corrected row within the shared training budget")
    prefix_positions = rng.sample(range(guaranteed), len(unique_required)) if unique_required else []
    rng.shuffle(unique_required)
    fixed = dict(zip(prefix_positions, unique_required, strict=True))
    required_set = set(unique_required)
    remaining = [index for index in range(size) if index not in required_set]
    rng.shuffle(remaining)
    shuffled = iter(remaining)
    order = [fixed[position] if position in fixed else next(shuffled) for position in range(size)]
    while len(order) < count:
        additional = list(range(size))
        rng.shuffle(additional)
        order.extend(additional)
    return order[:count]


def replay_order(path, train, domain, count, required):
    positions = {(row["review_id"], row["sentence_id"]): i for i, row in enumerate(train)}
    order = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["review_id"], row["sentence_id"]
        if row["domain"] != domain or key not in positions:
            raise ValueError(f"Schedule row outside {domain} training partition: {key}")
        order.append(positions[key])
    if len(order) != count or not set(required).issubset(order):
        raise ValueError("Schedule must match the training budget and contain every edited row")
    return order


def quadruples(row):
    return [Quadruple.from_dict(q) for q in row["quadruples"]]


def tokenize_training(tokenizer, rows, arm, prefix):
    source = [prefix + row["text"] for row in rows]
    inputs = tokenizer(
        source, max_length=MAX_INPUT, truncation=True, return_offsets_mapping=(arm == "span"),
    )
    labels = tokenizer(
        text_target=[serialize_paraphrase(quadruples(row)) for row in rows],
        max_length=MAX_LABEL, truncation=True,
    )["input_ids"]
    spans = None
    if arm == "span":
        from experiments.core.span import span_targets

        spans = []
        prefix_size = len(prefix)
        for row, offsets in zip(rows, inputs["offset_mapping"], strict=True):
            sentence_offsets = [
                (start - prefix_size, end - prefix_size) if start >= prefix_size else (0, 0)
                for start, end in offsets
            ]
            spans.append(span_targets(row["text"], quadruples(row), sentence_offsets))
    return inputs["input_ids"], labels, spans


def padded(values, padding, *, dtype, device):
    length = (max(map(len, values)) + 7) // 8 * 8
    if isinstance(values[0][0], (list, tuple)):
        rows = [list(row) + [[padding] * len(row[0])] * (length - len(row)) for row in values]
    else:
        rows = [list(row) + [padding] * (length - len(row)) for row in values]
    return torch.tensor(rows, dtype=dtype, device=device)


def source_batch(values, tokenizer, device):
    return {"input_ids": padded(values, tokenizer.pad_token_id, dtype=torch.long, device=device),
            "attention_mask": padded([[1] * len(row) for row in values], 0,
                                     dtype=torch.long, device=device)}


def train_arm(args, arm, tokenizer, rows, device):
    started = time.monotonic()
    seed_everything(args.seed)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, local_files_only=True).to(device)
    model.train()
    span_head = None
    parameters = list(model.parameters())
    if arm == "span":
        span_head = torch.nn.Linear(model.config.d_model, 4).to(device)
        parameters.extend(span_head.parameters())
        # Match the stochastic training stream after initializing the auxiliary head.
        seed_everything(args.seed)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0, foreach=False)
    inputs, labels, spans = tokenize_training(tokenizer, rows, arm, f"{args.domain}: ")
    positive_weight = torch.full((4,), 5.0, device=device) if spans is not None else None
    span_counts = None
    if spans is not None:
        values = [token for row in spans for token in row]
        span_counts = {
            name: {"positive": sum(token[index] == 1 for token in values),
                   "supervised": sum(token[index] >= 0 for token in values)}
            for index, name in enumerate(("target_start", "target_end", "opinion_start", "opinion_end"))
        }
        print(f"{arm} span supervision: {span_counts}", flush=True)
    running_loss = torch.zeros((), device=device)
    report_interval = min(20, args.steps)
    for step in range(1, args.steps + 1):
        begin = (step - 1) * args.batch_size
        end = step * args.batch_size
        encoded = source_batch(inputs[begin:end], tokenizer, device)
        target = padded(labels[begin:end], -100, dtype=torch.long, device=device)
        outputs = model(**encoded, labels=target, use_cache=False)
        loss = outputs.loss
        if span_head is not None:
            logits = span_head(outputs.encoder_last_hidden_state)
            targets = padded(spans[begin:end], -100, dtype=logits.dtype, device=device)
            valid = targets >= 0
            terms = F.binary_cross_entropy_with_logits(
                logits, targets.clamp_min(0), pos_weight=positive_weight, reduction="none",
            )
            loss = loss + args.span_loss_weight * (terms * valid).sum() / valid.sum().clamp_min(1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, foreach=False)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += loss.detach()
        if step % report_interval == 0 or step == args.steps:
            batch_count = step % report_interval or report_interval
            mean_loss = (running_loss / batch_count).item()
            if not torch.isfinite(torch.tensor(mean_loss)):
                raise RuntimeError(f"{arm} produced a non-finite loss at step {step}")
            running_loss.zero_()
            duration = time.monotonic() - started
            eta = duration / step * (args.steps - step)
            print(f"{arm} train {step}/{args.steps} loss={mean_loss:.4f} elapsed={duration:.1f}s eta={eta:.1f}s",
                  flush=True)
    return model, span_head, span_counts, time.monotonic() - started


@torch.inference_mode()
def evaluate_arm(args, arm, model, tokenizer, dev, known_aspects, device, *, split_name="dev"):
    started = time.monotonic()
    model.eval()
    inputs = tokenizer(
        [f"{args.domain}: " + row["text"] for row in dev],
        max_length=MAX_INPUT, truncation=True,
    )["input_ids"]
    order = sorted(range(len(inputs)), key=lambda index: len(inputs[index]))
    cases = [None] * len(dev)
    hit_cap = 0
    for start in range(0, len(order), args.dev_batch_size):
        batch_indices = order[start:start + args.dev_batch_size]
        encoded = source_batch([inputs[index] for index in batch_indices], tokenizer, device)
        sequences = model.generate(
            **encoded, num_beams=1, do_sample=False, max_new_tokens=args.max_new_tokens,
        ).cpu()
        if sequences.shape[1] == args.max_new_tokens + 1:
            hit_cap += sum(token not in (tokenizer.eos_token_id, tokenizer.pad_token_id)
                           for token in sequences[:, -1].tolist())
        generated = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        for index, raw in zip(batch_indices, generated, strict=True):
            row = dev[index]
            parsed = parse_paraphrase_generation(raw, known_aspects=known_aspects)
            cases[index] = {
                "review_id": row["review_id"], "sentence_id": row["sentence_id"], "text": row["text"],
                "gold_quadruples": row["quadruples"],
                "predicted_quadruples": [q.to_dict() for q in parsed.quadruples],
                "raw_generation": raw, "invalid_predictions": parsed.invalid_predictions,
            }
        completed = start + len(batch_indices)
        if completed == len(order) or completed % (5 * args.dev_batch_size) == 0:
            print(f"{arm} {split_name} {completed}/{len(order)} elapsed={time.monotonic() - started:.1f}s", flush=True)
    return cases, hit_cap, time.monotonic() - started


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = arguments()
    started = time.monotonic()
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    domain = args.domain
    train, dev, source = load_domain(domain, args.raw_root, args.seed)
    if not dev:
        raise ValueError(f"{domain} dev is empty")
    full_dev_count = len(dev)
    if args.dev_limit is not None:
        dev = dev[:args.dev_limit]
    corrected = train
    correction_digest = None
    if not args.without_corrections:
        from experiments.core.annotation import apply_corrections, snapshot_corrections

        manifest_snapshot = snapshot_corrections(args.corrections, args.output)
        corrected = apply_corrections(train, manifest_snapshot, domain=domain)
        correction_digest = sha256_file(manifest_snapshot)
    corrected_ids = {index for index, (before, after) in enumerate(zip(train, corrected, strict=True))
                     if before["quadruples"] != after["quadruples"]}
    count = args.batch_size * args.steps
    order = (replay_order(args.train_order_from, train, domain, count, corrected_ids)
             if args.train_order_from else row_order(len(train), count, args.seed, required=corrected_ids))
    unique_indices = set(order)
    audited_count = len(unique_indices & corrected_ids)
    known_aspects = {q["aspect"] for row in train for q in row["quadruples"]}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    revision_path = args.model / "revision.txt"
    model_revision = revision_path.read_text(encoding="utf-8").strip() if revision_path.exists() else None
    base_digest = sha256_file(args.model / "model.safetensors")
    for arm in args.arms:
        destination = args.output / arm
        destination.mkdir(parents=True, exist_ok=False)
        data = corrected if arm == "corrected" else train
        rows = [data[index] for index in order]
        print(f"{arm} starting, {domain} examples={len(rows)}, corrected-row IDs seen={audited_count}, "
              f"{domain} dev={len(dev)}/{full_dev_count}", flush=True)
        write_jsonl(destination / "train_order.jsonl",
                    ({"domain": domain, "review_id": row["review_id"], "sentence_id": row["sentence_id"],
                      "has_audited_correction": index in corrected_ids}
                     for index, row in zip(order, rows, strict=True)))
        metadata = {
            "domain": domain, "arm": arm, "seed": args.seed, "split": "dev", "split_mode": "clean_split",
            "sentiment_mode": SENTIMENT_MODE, "dataset_version": "oats_xml_v1", "device": str(device),
            "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
            "base_checkpoint": str(args.model), "base_revision": model_revision, "base_sha256": base_digest,
            "source_fingerprints": {domain: source},
            "optimizer": "AdamW", "learning_rate": args.learning_rate, "weight_decay": 0.0,
            "max_grad_norm": 1.0, "steps": args.steps, "batch_size": args.batch_size,
            "max_input_tokens": MAX_INPUT, "max_label_tokens": MAX_LABEL,
            "dev_batch_size": args.dev_batch_size, "max_new_tokens": args.max_new_tokens,
            "num_beams": 1, "dev_sentences": len(dev), "available_dev_sentences": full_dev_count,
            "dev_reviews": len({row["review_id"] for row in dev}),
            "training_aspect_inventory": sorted(known_aspects),
            "train_pool_sentences_by_domain": {domain: len(data)},
            "train_examples_seen_by_domain": {domain: len(rows)},
            "unique_train_examples_seen_by_domain": {domain: len(unique_indices)},
            "train_quadruples_seen": sum(len(row["quadruples"]) for row in rows),
            "train_order_sha256": sha256_file(destination / "train_order.jsonl"),
            "replayed_train_order_sha256": sha256_file(args.train_order_from) if args.train_order_from else None,
            "correction_manifest_sha256": correction_digest,
            "total_corrected_training_sentences": len(corrected_ids),
            "audited_training_sentences_seen": audited_count,
            "corrected_training_sentences_applied": audited_count if arm == "corrected" else 0,
            "input_prefixes": {domain: f"{domain}: "},
        }
        write_json(destination / "metadata.json", metadata)
        model, span_head, span_counts, training_seconds = train_arm(args, arm, tokenizer, rows, device)
        checkpoint = destination / "checkpoint"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        if span_head is not None:
            torch.save(span_head.state_dict(), checkpoint / "span_head.pt")
            metadata.update(span_loss_weight=args.span_loss_weight, span_positive_weight=5.0,
                            span_supervision=span_counts)
        cases, hit_cap, evaluation_seconds = evaluate_arm(args, arm, model, tokenizer, dev, known_aspects, device)
        metrics, diagnostics, errors = evaluate_records(cases, known_aspects=known_aspects)
        write_jsonl(destination / "predictions.jsonl", cases)
        write_json(destination / "diagnostic_metrics.json", diagnostics)
        write_jsonl(destination / "error_cases.jsonl", errors)
        metadata.update(
            training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
            generation_without_eos_at_cap=hit_cap,
            checkpoint_sha256=sha256_file(checkpoint / "model.safetensors"),
            predictions_sha256=sha256_file(destination / "predictions.jsonl"),
        )
        write_json(destination / "metadata.json", metadata)
        write_json(destination / "metrics.json", metrics)
        print(f"{arm} exact dev: {json.dumps(metrics)}", flush=True)
        del model, span_head
        if device.type == "mps":
            torch.mps.empty_cache()
    print(f"Finished {len(args.arms)} arm(s) in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
