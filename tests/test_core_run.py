import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.core.run import arguments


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
