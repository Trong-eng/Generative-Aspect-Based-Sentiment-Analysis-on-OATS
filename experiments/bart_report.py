"""Render tables and figures from six verified BART vs T5 comparisons."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


DOMAINS = {"hotels": ("Hotels", 980), "coursera": ("Coursera", 899),
           "amazon_ff": ("Amazon Fine Foods", 920)}
METHODS = {"gas": "GAS", "paraphrase": "Paraphrase"}
SCORES = ("precision", "recall", "exact_match_f1")


@dataclass(frozen=True)
class Pair:
    domain: str
    method: str
    test_count: int
    t5: tuple[float, float, float]
    bart: tuple[float, float, float]
    filename: str

    @property
    def delta(self) -> float:
        return 100 * (self.bart[2] - self.t5[2])

    @property
    def winner(self) -> str | None:
        if math.isclose(self.delta, 0, rel_tol=0, abs_tol=1e-10):
            return None
        return "BART-base" if self.delta > 0 else "T5-base"

    def cells(self) -> list[str]:
        return [
            DOMAINS[self.domain][0], METHODS[self.method], str(self.test_count),
            *(f"{100 * value:.2f}" for value in (*self.t5, *self.bart)),
            f"{self.delta:+.2f}",
        ]


def read_pairs(directory: Path) -> list[Pair]:
    rows = []
    test_fingerprints = {}
    for method in METHODS:
        for domain, (_, test_count) in DOMAINS.items():
            name = f"{domain}_{method}_t5-base_vs_facebook-bart-base"
            path = directory / f"{name}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            identity = data["compatibility"]
            expected = {"domain": domain, "seed": 42, "split_mode": "provided_split",
                        "evaluation_split": "test"}
            if data["comparison"] != name or any(identity.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{path.name}: expected {domain} provided_split/test with seed 42")
            if data["sample_counts"]["test"] != test_count:
                raise ValueError(f"{path.name}: expected {test_count} test samples")
            fingerprint = identity.get("split_fingerprint")
            if (not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint)
                    or test_fingerprints.setdefault(domain, fingerprint) != fingerprint):
                raise ValueError(f"{path.name}: invalid or inconsistent test fingerprint")

            models = {model["role"]: model for model in data["models"]}
            if len(data["models"]) != 2 or set(models) != {"baseline", "candidate"}:
                raise ValueError(f"{path.name}: expected one baseline and one candidate")
            for role, backbone in (("baseline", "t5-base"), ("candidate", "facebook/bart-base")):
                model = models[role]
                if model["model_type"] != method or model["model_backbone"] != backbone:
                    raise ValueError(f"{path.name}: wrong formulation or backbone for {role}")
                if any(type(model[key]) not in (float, int) or not 0 <= model[key] <= 1 for key in SCORES):
                    raise ValueError(f"{path.name}: invalid scores for {role}")
            t5 = tuple(models["baseline"][key] for key in SCORES)
            bart = tuple(models["candidate"][key] for key in SCORES)
            if not math.isclose(data["exact_match_f1_delta"], bart[2] - t5[2], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{path.name}: stored exact-match F1 delta disagrees with scores")
            rows.append(Pair(domain, method, test_count, t5, bart, path.name))
    return rows


def markdown_table(rows: list[Pair], json_prefix: str) -> str:
    lines = [
        "| Domain | Phương pháp | Số mẫu test | T5 P (%) | T5 R (%) | T5 F1 (%) | "
        "BART P (%) | BART R (%) | BART F1 (%) | ΔF1 (điểm %) | JSON |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        link = PurePosixPath(json_prefix) / row.filename
        lines.append("| " + " | ".join([*row.cells(), f"[JSON]({link})"]) + " |")
    return "\n".join(lines) + "\n"


def latex_rows(rows: list[Pair]) -> str:
    return "\n".join(" & ".join(row.cells()) + r" \\" for row in rows) + "\n"


def findings(rows: list[Pair]) -> tuple[str, str]:
    # Compare the full precision scores. Machine-level round-off is a tie.
    winners = [row.winner for row in rows]
    abstract = (
        f"BART-base led in {winners.count('BART-base')} of {len(rows)} pairs, "
        f"T5-base led in {winners.count('T5-base')}, and {winners.count(None)} tied "
        "in exact-match F1 at seed 42."
    )
    by_pair = []
    by_domain = []
    for domain, (label, _) in DOMAINS.items():
        pairs = [row for row in rows if row.domain == domain]
        for row in pairs:
            result = row.winner
            method = METHODS[row.method]
            if result is None:
                by_pair.append(fr"{label}, {method}: the two backbones tied at {100 * row.t5[2]:.2f}\%")
            else:
                lead, other = (row.bart, row.t5) if result == "BART-base" else (row.t5, row.bart)
                by_pair.append(
                    fr"{label}, {method}: {result} led by {abs(row.delta):.2f} F1 points "
                    fr"({100 * lead[2]:.2f}\% versus {100 * other[2]:.2f}\%)"
                )
        ordering = {row.winner for row in pairs}
        if ordering == {None}:
            by_domain.append(f"{label} tied in both formulations.")
        elif None in ordering:
            by_domain.append(f"{label} had a tie in one formulation.")
        elif len(ordering) == 1:
            by_domain.append(f"{label} favored {ordering.pop()} in both formulations.")
        else:
            by_domain.append(f"{label} reversed the backbone ordering between GAS and Paraphrase.")
    return abstract, ".\n".join(by_pair) + ".\n\n" + "\n".join(by_domain)


def execution_report(
    rows: list[Pair], *, gpu: str, bart_commit: str, t5_commit: str,
    artifact_root: str, best_epochs: dict[tuple[str, str], int],
) -> str:
    lines = [
        "# Thanh_04 — So sánh BART-base và T5-base trên OATS",
        "",
        "## Thiết kế và provenance",
        "",
        f"- GPU BART: {gpu}. Commit BART: `{bart_commit}`. Commit T5: `{t5_commit}`.",
        f"- Checkpoint, log và artifacts BART: `{artifact_root}`.",
        "- Sáu cặp dùng split TXT `provided_split`, seed 42, 20 epoch, batch size 16 "
        "và greedy decoding với giới hạn 128 token mới. Các checkpoint được chọn theo "
        "exact-match F1 trên dev rồi chấm trên test.",
        "- Mỗi cặp khớp domain, phương pháp, dữ liệu và giao thức chấm. Mỗi backbone "
        "dùng tokenizer và các mặc định giải mã riêng ngoài các tùy chọn đã thống nhất.",
        "",
        "## Kết quả test",
        "",
        "ΔF1 là 100 × (F1 BART − F1 T5), tính trước khi làm tròn.",
        "",
        markdown_table(rows, "results/bart_vs_t5_seed42").rstrip(),
        "",
        "![Exact-match F1 của T5 và BART](results/bart_vs_t5_seed42/bart_vs_t5_seed42.png)",
        "",
        "## Đọc kết quả theo domain",
        "",
    ]
    for domain, (label, _) in DOMAINS.items():
        details = []
        for row in rows:
            if row.domain == domain:
                best = best_epochs[(domain, row.method)]
                details.append(
                    f"{METHODS[row.method]}: {row.winner or 'hòa'}, Δ {row.delta:+.2f} điểm phần trăm, "
                    f"BART chọn epoch {best}"
                )
        lines.append(f"- **{label}** — " + " / ".join(details) + ".")
    lines.extend([
        "",
        "Đây là kết quả trên một seed và các split TXT có sẵn. Các file TXT thiếu review ID, "
        "nên không xác minh được overlap ở cấp review. Nghiên cứu bổ sung nhãn dùng "
        "`clean_split` theo review và là một phép đối chứng riêng.",
        "",
        "Tái tạo bảng và biểu đồ bằng bộ đọc sáu JSON:",
        "",
        "```powershell",
        "python -m experiments.bart_report --comparisons report/results/bart_vs_t5_seed42 --output-dir bart_report_build",
        "```",
        "",
    ])
    return "\n".join(lines)


def read_provenance(rows: list[Pair], bart_experiments: Path, t5_experiments: Path):
    commits = {"bart": set(), "t5": set()}
    epochs = {}
    for row in rows:
        for backbone, root in (("bart", bart_experiments), ("t5", t5_experiments)):
            experiment = root / f"{row.method}_{backbone}_{row.domain}_seed42"
            metadata = json.loads((experiment / "metadata.json").read_text(encoding="utf-8"))
            commit = metadata.get("git_commit")
            if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ValueError(f"{experiment}: missing Git commit")
            commits[backbone].add(commit)
            if backbone == "bart":
                summary = json.loads((experiment / "training_summary.json").read_text(encoding="utf-8"))
                best = json.loads((experiment / "best_checkpoint.json").read_text(encoding="utf-8"))
                epoch = best["epoch"]
                if (summary["epochs_completed"] != 20 or not 1 <= epoch <= 20
                        or summary["best_checkpoint"] != best["path"]):
                    raise ValueError(f"{experiment}: expected 20 epochs and a matching best checkpoint")
                epochs[row.domain, row.method] = epoch
    if any(len(group) != 1 for group in commits.values()):
        raise ValueError("Expected one training commit per backbone across all six pairs")
    return commits["bart"].pop(), commits["t5"].pop(), epochs


def plot(rows: list[Pair], output_dir: Path, *, language: str = "en") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.8, 4.4))
    axis_label, footnote = {
        "en": ("Exact-match F1 (%)", "OATS test · provided_split · seed 42"),
        "vi": ("F1 so khớp chính xác (%)", "Tập kiểm thử OATS · provided_split · seed 42"),
    }[language]
    ymax = max(100 * max(row.t5[2], row.bart[2]) for row in rows)
    top = min(110, max(10, math.ceil((ymax + 5) / 5) * 5))
    labels = ["Hotels", "Coursera", "Amazon\nFine Foods"]
    for ax, (panel, method) in zip(axes, zip("ab", METHODS)):
        group = [row for row in rows if row.method == method]
        for offset, field, label, color in (
            (-0.19, "t5", "T5-base", "#176486"),
            (0.19, "bart", "BART-base", "#B85D25"),
        ):
            values = [100 * getattr(row, field)[2] for row in group]
            bars = ax.bar([i + offset for i in range(3)], values, width=0.34, label=label, color=color)
            ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3, fontsize=9)
        ax.set(title=f"({panel}) {METHODS[method]}", ylim=(0, top), ylabel=axis_label)
        ax.set_xticks(range(3), labels)
        ax.tick_params(axis="y", labelleft=True)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.text(0.5, 0.02, footnote, ha="center")
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"bart_vs_t5_seed42.{extension}", dpi=240)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparisons", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--plot-language", choices=("en", "vi"), default="en",
                        help="Language for the chart axis label and footnote")
    parser.add_argument("--json-prefix", default="results/bart_vs_t5_seed42",
                        help="Relative JSON link prefix used in the Markdown table")
    parser.add_argument("--artifact-root", type=Path, help="Local BART artifact root for the execution report")
    parser.add_argument("--baseline-root", type=Path, help="Local directory with the six T5 experiments")
    parser.add_argument("--gpu", help="GPU recorded in the BART preflight log")
    args = parser.parse_args(argv)
    report_args = (args.artifact_root, args.baseline_root, args.gpu)
    if any(report_args) and not all(report_args):
        parser.error("--artifact-root, --baseline-root and --gpu must be supplied together")
    rows = read_pairs(args.comparisons)
    if all(report_args):
        bart_commit, t5_commit, epochs = read_provenance(
            rows, args.artifact_root / "experiments", args.baseline_root
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(rows, args.output_dir, language=args.plot_language)
    (args.output_dir / "table.md").write_text(markdown_table(rows, args.json_prefix), encoding="utf-8")
    (args.output_dir / "bart_vs_t5_rows.tex").write_text(
        "\\newcommand{\\BartComparisonRows}{%\n" + latex_rows(rows) + "}\n", encoding="utf-8"
    )
    abstract, discussion = findings(rows)
    (args.output_dir / "bart_vs_t5_abstract.tex").write_text(abstract + "\n", encoding="utf-8")
    (args.output_dir / "bart_vs_t5_discussion.tex").write_text(discussion + "\n", encoding="utf-8")
    if all(report_args):
        report = execution_report(
            rows, gpu=args.gpu, bart_commit=bart_commit, t5_commit=t5_commit,
            artifact_root=args.artifact_root.as_posix(), best_epochs=epochs,
        )
        (args.output_dir / "Thanh_04_BART_vs_T5_Seed42.md").write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
