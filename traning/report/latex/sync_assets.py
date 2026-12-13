"""Copy saved report assets and generate a fully referenced confusion appendix."""

import re
import shutil
from pathlib import Path


LATEX = Path(__file__).resolve().parent
REPORT = LATEX.parent
FIGURES = LATEX / "figures"
TABLES = LATEX / "tables"


def copy_assets():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    for path in (REPORT / "figures").glob("*.png"):
        shutil.copy2(path, FIGURES / path.name)
    for path in (REPORT / "confusion_matrices").glob("*.png"):
        shutil.copy2(path, FIGURES / path.name)
    for path in (REPORT / "tables").glob("*.tex"):
        text = path.read_text(encoding="utf-8")
        text = text.replace("\\hline\n", "")
        lines = text.splitlines()
        if lines and lines[0].startswith("\\begin{tabular}"):
            lines.insert(1, "\\toprule")
            if len(lines) > 2:
                lines.insert(3, "\\midrule")
            lines.insert(-1, "\\bottomrule")
        (TABLES / path.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    for path in (REPORT / "confusion_matrices").glob("*.tex"):
        text = path.read_text(encoding="utf-8").replace("\\hline\n", "")
        lines = text.splitlines()
        if lines and lines[0].startswith("\\begin{tabular}"):
            lines.insert(1, "\\toprule")
            if len(lines) > 2:
                lines.insert(3, "\\midrule")
            lines.insert(-1, "\\bottomrule")
        (TABLES / path.name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def humanize(stem):
    return stem.replace("_", " ").replace("rawagreefalse", "without raw agreement").replace("rawagreetrue", "with raw agreement")


def confusion_appendix():
    key = {
        "v1_v2_rule_side_by_side",
        "final_viewed_test_counts",
        "final_viewed_test_row_normalized",
        "final_viewed_test_column_normalized",
        "final_training",
        "cv_augmentation_off_vs_on",
        "gestures_only_ml_vs_rule",
    }
    paths = sorted((REPORT / "confusion_matrices").glob("*.png"))
    additional = [path for path in paths if path.stem not in key]
    lines = [
        "\\chapter{Additional Confusion Matrices}",
        "\\label{app:confusions}",
        "This appendix catalogues every additional saved confusion-matrix figure. "
        "Each figure is referenced here and uses the consistent class order described in the main text.",
    ]
    indexed = []
    for index, path in enumerate(additional, start=1):
        indexed.append(
            (
                path,
                "fig:appendix-confusion-%d" % index,
                humanize(path.stem).title(),
            )
        )
    for group_start in range(0, len(indexed), 4):
        group = indexed[group_start : group_start + 4]
        references = ["Figure~\\ref{%s}" % item[1] for item in group]
        lines.append(
            ", ".join(references[:-1])
            + (", and " if len(references) > 1 else "")
            + references[-1]
            + " present the following saved matrix views."
        )
        lines.extend(["\\begin{figure}[p]", "\\centering"])
        for item_index, (path, label, title) in enumerate(group):
            lines.extend(
                [
                    "\\begin{subfigure}{0.47\\textwidth}",
                    "\\centering",
                    "\\includegraphics[width=\\textwidth]{%s}" % path.name,
                    "\\caption{%s.}" % title,
                    "\\label{%s}" % label,
                    "\\end{subfigure}",
                ]
            )
            if item_index % 2 == 0 and item_index + 1 < len(group):
                lines.append("\\hfill")
            elif item_index + 1 < len(group):
                lines.append("\\par\\medskip")
        lines.extend(
            [
                "\\caption{Additional confusion matrices.}",
                "\\end{figure}",
                "\\clearpage",
            ]
        )
    (LATEX / "appendices" / "D_confusions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    copy_assets()
    confusion_appendix()
    print("Copied report assets and generated confusion appendix.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
