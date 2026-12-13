"""Reject result-like literals in prose outside numbers.tex and generated tables."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PERCENT = re.compile(r"(?<![\\\w])\d+(?:\.\d+)?\s*\\?%")
UNIT = re.compile(r"(?<![\\\w])\d+(?:\.\d+)?\s*(?:ms|FPS|MB|GB)\b", re.I)
DECIMAL = re.compile(r"(?<![\\\w])0\.\d{2,}")
ALLOWED_FILES = {"numbers.tex"}
ALLOWED_ENVS = ("tabular", "figure")


def strip_allowed(text):
    text = re.sub(r"%.*", "", text)
    text = re.sub(r"\d+(?:\.\d+)?\\(?:textwidth|linewidth)", "", text)
    for environment in ALLOWED_ENVS:
        text = re.sub(
            r"\\begin\{%s\}.*?\\end\{%s\}" % (environment, environment),
            "",
            text,
            flags=re.S,
        )
    return text


def main():
    failures = []
    for path in list(ROOT.glob("*.tex")) + list((ROOT / "chapters").glob("*.tex")) + list((ROOT / "appendices").glob("*.tex")):
        if path.name in ALLOWED_FILES:
            continue
        text = strip_allowed(path.read_text(encoding="utf-8"))
        for regex, kind in ((PERCENT, "percentage"), (UNIT, "unit result"), (DECIMAL, "decimal result")):
            for match in regex.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                failures.append("{}:{} {}: {}".format(path.relative_to(ROOT), line, kind, match.group(0)))
    if failures:
        print("Hard-typed result-like numbers found:")
        for failure in failures:
            print(failure)
        return 1
    print("Numerical prose check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
