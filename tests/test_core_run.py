import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.core.run import arguments, replay_order


@pytest.mark.parametrize(
    ("cli", "domain", "arms", "directory"),
    [
        ([], "coursera", ("baseline", "corrected", "span"), "pilot"),
        (["--domain", "amazon_ff"], "amazon_ff", ("baseline", "corrected"), "pilot_amazon_ff"),
        (["--domain", "hotels"], "hotels", ("baseline", "corrected"), "pilot_hotels"),
    ],
)
def test_domain_specific_run_defaults(cli, domain, arms, directory):
    args = arguments(cli)
    assert args.domain == domain
    assert args.arms == arms
    assert args.output.name == directory
    assert args.corrections.name == f"{domain}_train_corrections.json"


def test_replay_preserves_schedule_including_withdrawn_edits(tmp_path):
    train = [{"review_id": "r", "sentence_id": str(i)} for i in range(3)]
    schedule = tmp_path / "train_order.jsonl"
    rows = [dict(train[i], domain="hotels", has_audited_correction=True) for i in (2, 0)]
    schedule.write_text("\n".join(map(json.dumps, rows)))
    assert replay_order(schedule, train, "hotels", 2, {0}) == [2, 0]
    with pytest.raises(ValueError, match="every edited row"):
        replay_order(schedule, train, "hotels", 2, {1})
    with pytest.raises(ValueError, match="outside"):
        replay_order(schedule, train, "coursera", 2, {0})
