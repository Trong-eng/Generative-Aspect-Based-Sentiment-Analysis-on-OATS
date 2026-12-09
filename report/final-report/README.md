# Group 08 final report

Build from a staging copy of this directory to keep generated files out of the
source checkout. From the staging directory with TeX Live on PATH, run:

    xelatex -interaction=nonstopmode -halt-on-error main.tex
    bibtex main
    xelatex -interaction=nonstopmode -halt-on-error main.tex
    xelatex -interaction=nonstopmode -halt-on-error main.tex

The build produces `main.pdf`. Keep `materials/` beside `main.tex`, including the
logo, annotation-study attachments, and BART comparison figure and TeX files.

To regenerate the BART comparison assets with Python and Matplotlib, run from
the repository root:

    python -m experiments.bart_report --comparisons report/results/bart_vs_t5_seed42 --output-dir <staging-directory>

Copy the generated PDF and `.tex` files into `materials/` of the staging copy.
The PNG is the Markdown version of the same chart. The LaTeX ZIP also contains a
standalone copy of the renderer and comparison JSON files. From its root:

    python bart_comparison/bart_report.py --comparisons bart_comparison/comparisons --output-dir <staging-directory>
