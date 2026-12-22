"""Compare pytest-benchmark results of two builds and write a Markdown report.

Each side is one or more JSON files from separate runs, ideally alternating
between the builds on one machine. A benchmark counts as changed only if every
run of one side beat every run of the other and the best runs differ by more
than 10%, so neither noise nor the size of the benchmark decides: most of them
take well under a microsecond.

Usage: python scripts/compare_benchmarks.py base-*.json --pr pr-*.json
           [--report FILE] [--github-output FILE]
"""

import argparse
import json

CHANGED = 0.10
SEVERE = 0.30


def load(paths):
    """Median seconds per benchmark name, one entry per run that has it."""
    runs = {}
    for path in paths:
        with open(path) as f:
            for bench in json.load(f)["benchmarks"]:
                runs.setdefault(bench["name"], []).append(bench["stats"]["median"])
    return runs


def fmt(seconds):
    for unit, scale in (("ns", 1e9), ("µs", 1e6), ("ms", 1e3)):
        if seconds * scale < 1000:
            return f"{seconds * scale:.1f} {unit}"
    return f"{seconds:.2f} s"


def compare(base, pr):
    """Rows of (status, name, base, PR, change); change is None if not in both."""
    rows = []
    for name in sorted(base.keys() | pr.keys()):
        old, new = base.get(name), pr.get(name)
        if old is None or new is None:
            rows.append(("🆕" if old is None else "🗑️", name, old, new, None))
            continue
        change = min(new) / min(old) - 1
        if min(new) > max(old) and change > CHANGED:
            status = "❌" if change > SEVERE else "⚠️"
        elif max(new) < min(old) and change < -CHANGED:
            status = "✅"
        else:
            status = "➖"
        rows.append((status, name, old, new, change))
    return rows


def table(rows):
    lines = [
        "| | Benchmark | Base | PR | Change |",
        "|:-:|:--|--:|--:|--:|",
    ]
    for status, name, old, new, change in rows:
        short = name.replace("test_", "", 1).replace("_bench", "")
        cells = [fmt(min(side)) if side else "–" for side in (old, new)]
        delta = "–" if change is None else f"{change:+.1%}"
        lines.append(f"| {status} | `{short}` | {cells[0]} | {cells[1]} | {delta} |")
    return lines


def report(rows, runs):
    order = {"❌": 0, "⚠️": 1, "✅": 2, "🆕": 3, "🗑️": 4}
    changed = [row for row in rows if row[0] in order]
    changed.sort(key=lambda row: (order[row[0]], -abs(row[4] or 0)))
    same = [row for row in rows if row[0] not in order]
    lines = ["## 📊 Benchmark Comparison Results", ""]
    lines += table(changed) if changed else ["No benchmark changed."]
    lines += ["", f"<details><summary>{len(same)} without a clear change</summary>", ""]
    lines += [*table(same), "", "</details>", ""]
    lines.append(
        f"Best median of {runs} alternating runs per side. ❌ slower by more than "
        f"{SEVERE:.0%}, ⚠️ by more than {CHANGED:.0%}, ✅ faster by more than "
        f"{CHANGED:.0%}; in each case every run agrees. 🆕 new, 🗑️ removed."
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", nargs="+")
    parser.add_argument("--pr", nargs="+", required=True)
    parser.add_argument("--report")
    parser.add_argument("--github-output")
    args = parser.parse_args()
    rows = compare(load(args.base), load(args.pr))
    text = report(rows, min(len(args.base), len(args.pr)))
    print(text)
    if args.report:
        with open(args.report, "w") as f:
            f.write(text)
    if args.github_output:
        severe = str(any(row[0] == "❌" for row in rows)).lower()
        with open(args.github_output, "a") as f:
            f.write(f"has_regression={severe}\n")


if __name__ == "__main__":
    main()
