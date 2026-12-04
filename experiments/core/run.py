"""Train and compare four controlled T5-small ASQP arms on OATS Coursera dev."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from capstone.data.cleaning import clean_dataset
from capstone.data.parser import parse_oats_xml
from capstone.data.paths import resolve_domain_paths
from capstone.data.serialization import sha256_file
from capstone.data.splitting import split_reviews
from capstone.evaluation import evaluate_records
from capstone.models.paraphrase import parse_paraphrase_generation, serialize_paraphrase
from capstone.training.seed import seed_everything
from capstone.types import Quadruple

TARGET = "coursera"
ARMS = ("baseline", "corrected", "span", "pooled")
SENTIMENT_MODE = "paper_compatible"
MAX_INPUT = 128
MAX_LABEL = 128
SOURCE_PREFIXES = {domain: f"{domain}: " for domain in (TARGET, "amazon_ff", "hotels")}
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = ROOT / "artifacts" / "core_experiments"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACTS / "t5-small")
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACTS / "pilot")
    parser.add_argument(
        "--corrections", type=Path,
        default=Path(__file__).with_name("coursera_train_corrections.json"),
    )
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
    args = parser.parse_args()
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
    dev = [row.to_dict() for review in split["dev"] for row in review.sentences] if domain == TARGET else []
    return train, dev, {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                        "sha256": sha256_file(path)}


def pooled_counts(batch_size, steps):
    slots = (TARGET, "amazon_ff", TARGET, "hotels")
    return Counter(slots[index % len(slots)] for index in range(steps * batch_size))


def row_order(size, count, seed, *, required=(), guarantee_within=None):
    """Shuffle without replacement per epoch and force required rows into the prefix once."""
    rng = random.Random(seed)
    if not size:
        raise ValueError("training partition is empty")
    unique_required = sorted(set(required))
    guaranteed = min(guarantee_within or count, count, size)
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


def schedule(args, arm, train, target_order):
    count = args.steps * args.batch_size
    if arm != "pooled":
        return [(TARGET, index) for index in target_order]
    slots = (TARGET, "amazon_ff", TARGET, "hotels")
    counts = pooled_counts(args.batch_size, args.steps)
    orders = {TARGET: iter(target_order)}
    for domain in ("amazon_ff", "hotels"):
        orders[domain] = iter(row_order(len(train[domain]), counts[domain], args.seed))
    return [(domain, next(orders[domain])) for domain in (slots[i % len(slots)] for i in range(count))]


def quadruples(row):
    return [Quadruple.from_dict(q) for q in row["quadruples"]]


def tokenize_training(tokenizer, rows, arm):
    source = [SOURCE_PREFIXES[domain] + row["text"] for domain, row in rows]
    inputs = tokenizer(
        source, max_length=MAX_INPUT, truncation=True, return_offsets_mapping=(arm == "span"),
    )
    labels = tokenizer(
        text_target=[serialize_paraphrase(quadruples(row)) for _, row in rows],
        max_length=MAX_LABEL, truncation=True,
    )["input_ids"]
    spans = None
    if arm == "span":
        from experiments.core.span import span_targets

        spans = []
        for (domain, row), offsets in zip(rows, inputs["offset_mapping"], strict=True):
            prefix_size = len(SOURCE_PREFIXES[domain])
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
    inputs, labels, spans = tokenize_training(tokenizer, rows, arm)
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
def evaluate_arm(args, arm, model, tokenizer, dev, known_aspects, device):
    started = time.monotonic()
    model.eval()
    inputs = tokenizer(
        [SOURCE_PREFIXES[TARGET] + row["text"] for row in dev],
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
            print(f"{arm} dev {completed}/{len(order)} elapsed={time.monotonic() - started:.1f}s", flush=True)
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
    target_train, dev, target_source = load_domain(TARGET, args.raw_root, args.seed)
    if not dev:
        raise ValueError("Coursera dev is empty")
    full_dev_count = len(dev)
    if args.dev_limit is not None:
        dev = dev[:args.dev_limit]
    all_training = {TARGET: target_train}
    sources = {TARGET: target_source}
    if "pooled" in args.arms:
        for domain in ("amazon_ff", "hotels"):
            all_training[domain], _, sources[domain] = load_domain(domain, args.raw_root, args.seed)
    corrected = target_train
    correction_digest = None
    if not args.without_corrections:
        from experiments.core.annotation import apply_corrections, snapshot_corrections

        manifest_snapshot = snapshot_corrections(args.corrections, args.output)
        corrected = apply_corrections(target_train, manifest_snapshot)
        correction_digest = sha256_file(manifest_snapshot)
    corrected_ids = {index for index, (before, after) in enumerate(zip(target_train, corrected, strict=True))
                     if before["quadruples"] != after["quadruples"]}
    count = args.batch_size * args.steps
    target_order = row_order(
        len(target_train), count, args.seed, required=corrected_ids,
        guarantee_within=pooled_counts(args.batch_size, args.steps)[TARGET],
    )
    known_aspects = {q["aspect"] for row in target_train for q in row["quadruples"]}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    revision_path = args.model / "revision.txt"
    model_revision = revision_path.read_text(encoding="utf-8").strip() if revision_path.exists() else None
    base_digest = sha256_file(args.model / "model.safetensors")
    planned = {arm: schedule(args, arm, all_training, target_order) for arm in args.arms}
    for arm in args.arms:
        destination = args.output / arm
        destination.mkdir(parents=True, exist_ok=False)
        plan = planned[arm]
        data = all_training if arm != "corrected" else {TARGET: corrected}
        rows = [(domain, data[domain][index]) for domain, index in plan]
        counts = Counter(domain for domain, _ in plan)
        seen = sorted({index for domain, index in plan if domain == TARGET and index in corrected_ids})
        print(f"{arm} starting, examples={dict(counts)}, corrected-row IDs seen={len(seen)}, "
              f"Coursera dev={len(dev)}/{full_dev_count}", flush=True)
        write_jsonl(destination / "train_order.jsonl",
                    ({"domain": domain, "review_id": row["review_id"], "sentence_id": row["sentence_id"],
                      "has_audited_correction": domain == TARGET and index in corrected_ids}
                     for (domain, index), (_, row) in zip(plan, rows, strict=True)))
        metadata = {
            "arm": arm, "seed": args.seed, "split": "dev", "split_mode": "clean_split",
            "sentiment_mode": SENTIMENT_MODE, "dataset_version": "oats_xml_v1", "device": str(device),
            "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
            "base_checkpoint": str(args.model), "base_revision": model_revision, "base_sha256": base_digest,
            "source_fingerprints": {domain: sources[domain] for domain in counts},
            "optimizer": "AdamW", "learning_rate": args.learning_rate, "weight_decay": 0.0,
            "max_grad_norm": 1.0, "steps": args.steps, "batch_size": args.batch_size,
            "max_input_tokens": MAX_INPUT, "max_label_tokens": MAX_LABEL,
            "dev_batch_size": args.dev_batch_size, "max_new_tokens": args.max_new_tokens,
            "num_beams": 1, "dev_sentences": len(dev), "available_dev_sentences": full_dev_count,
            "dev_reviews": len({row["review_id"] for row in dev}),
            "training_aspect_inventory": sorted(known_aspects),
            "train_pool_sentences_by_domain": {domain: len(data[domain]) for domain in counts},
            "train_examples_seen_by_domain": dict(counts),
            "unique_train_examples_seen_by_domain": {
                domain: len({index for seen_domain, index in plan if seen_domain == domain})
                for domain in counts
            },
            "train_order_sha256": sha256_file(destination / "train_order.jsonl"),
            "correction_manifest_sha256": correction_digest,
            "total_corrected_training_sentences": len(corrected_ids),
            "audited_training_sentences_seen": len(seen),
            "corrected_training_sentences_applied": len(seen) if arm == "corrected" else 0,
            "input_prefixes": {domain: SOURCE_PREFIXES[domain] for domain in counts},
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
