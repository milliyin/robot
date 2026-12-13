"""List every visible TODO placeholder in the LaTeX source tree."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    rows = []
    paths = (
        list(ROOT.glob("*.tex"))
        + list((ROOT / "chapters").glob("*.tex"))
        + list((ROOT / "appendices").glob("*.tex"))
    )
    for path in sorted(paths):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\\TODO\{([^}]+)\}", text):
            line = text.count("\n", 0, match.start()) + 1
            rows.append(
                (
                    str(path.relative_to(ROOT)).replace("\\", "/"),
                    line,
                    match.group(1),
                )
            )
    output = [
        "# LaTeX report TODO list",
        "",
        "Every placeholder below is intentionally rendered as a visible red box.",
        "",
    ]
    for path, line, text in rows:
        output.append("- `{}` line {}: {}".format(path, line, text))
    output.extend(
        [
            "",
            "## Unavailable or pending numerical results",
            "",
            "- Fresh independent test: pending; no fresh-test file was read.",
            "- Jetson/TensorRT measurements: pending; no on-device measurements exist.",
            "- V1 per-class P/R/F1 and prediction-derived curves: unavailable because no v1 checkpoint or predictions were saved.",
            "- Subject, physical-hand, background, and lighting counts: absent from saved metadata.",
        ]
    )
    (ROOT / "TODO_LIST.md").write_text("\n".join(output) + "\n", encoding="utf-8")
    print("Wrote {} TODO placeholders.".format(len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
