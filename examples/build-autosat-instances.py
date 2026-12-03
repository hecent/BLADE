"""Build an AutoSAT instance set from folders of CNF files.

Screens every ``*.cnf`` under the source folders with baseline EasySAT and
keeps the instances it solves within a CPU-time window, so that every
candidate solver gets a meaningful score (neither trivial nor a timeout).
Kissat labels the kept instances; instances Kissat cannot solve, or on
which it disagrees with EasySAT, are dropped. The selection is copied into
one folder with a ``labels.json`` that ``AutoSAT(instances=...)`` reads,
and ``screening.json`` records every measurement:

    uv run python examples/build-autosat-instances.py \\
        --sources cnf_tests/unz_CNP cnf_tests/unz_Zamkeller_train \\
        --out cnf_tests/autosat-small

CPU times are measured with many solvers running at once, so they are
somewhat higher than on an idle machine; the window is a guide, not exact.
"""

import argparse
import json
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from iohblade.benchmarks.sat import AutoSAT

KISSAT = Path("tools/kissat-sc2023/build/kissat")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-seconds", type=float, default=2.0)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--screen-timeout", type=int, default=120, help="CPU s per run")
    parser.add_argument("--max-mb", type=float, default=120, help="skip larger")
    parser.add_argument(
        "--max-per-family",
        type=int,
        default=None,
        help="keep at most this many per source folder (fastest first)",
    )
    parser.add_argument("--jobs", type=int, default=32, help="parallel solvers")
    parser.add_argument("--kissat", type=Path, default=KISSAT)
    return parser.parse_args()


def run_all(probe, binary, paths, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda p: probe._run(binary, str(p)), paths))


if __name__ == "__main__":
    args = parse_args()
    if not args.kissat.exists():
        raise SystemExit(f"Kissat not found at {args.kissat}; build it first.")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; choose a new folder.")

    # Every CNF under each source folder; the folder name is its family.
    candidates = []
    for source in args.sources:
        for path in sorted(source.rglob("*.cnf")):
            if path.stat().st_size <= args.max_mb * 1e6:
                candidates.append((source.name, path))
    print(f"Screening {len(candidates)} instances from {len(args.sources)} folders")

    probe = AutoSAT(
        [candidates[0][1]], timeout=args.screen_timeout, n_workers=args.jobs
    )
    with tempfile.TemporaryDirectory() as build_dir:
        easysat, error = probe._compile(probe.baseline_heuristics, Path(build_dir))
        if error:
            raise SystemExit(f"Baseline EasySAT failed to compile: {error}")
        base = run_all(probe, easysat, [p for _, p in candidates], args.jobs)

    in_window = [
        (fam, p, b)
        for (fam, p), b in zip(candidates, base)
        if b["status"] in ("SAT", "UNSAT")
        and args.min_seconds <= b["cpu"] <= args.max_seconds
    ]
    print(f"{len(in_window)} solved by EasySAT in the window; labelling with Kissat")
    kissat = run_all(
        probe, args.kissat.resolve(), [p for _, p, _ in in_window], args.jobs
    )

    selected, report = [], []
    for (fam, path), b in zip(candidates, base):
        report.append(
            {
                "family": fam,
                "file": path.name,
                "easysat": b["status"],
                "easysat_cpu": round(b["cpu"], 2),
            }
        )
    by_path = {str(p): r for (_, p, _), r in zip(in_window, kissat)}
    for row, (fam, path) in zip(report, candidates):
        k = by_path.get(str(path))
        if k is None:
            row["kept"] = "outside window"
            continue
        row["kissat"], row["kissat_cpu"] = k["status"], round(k["cpu"], 2)
        if k["status"] not in ("SAT", "UNSAT"):
            row["kept"] = "no Kissat label"
        elif k["status"] != row["easysat"]:
            row["kept"] = "EasySAT and Kissat disagree"
        else:
            row["kept"] = "yes"
            selected.append((fam, path, row))

    if args.max_per_family:
        capped, counts = [], Counter()
        for fam, path, row in sorted(selected, key=lambda s: s[2]["easysat_cpu"]):
            if counts[fam] < args.max_per_family:
                capped.append((fam, path, row))
                counts[fam] += 1
            else:
                row["kept"] = "over the per-family cap"
        selected = capped

    args.out.mkdir(parents=True, exist_ok=True)
    labels = {}
    for fam, path, row in selected:
        name = f"{fam}__{path.name}"
        shutil.copy2(path, args.out / name)
        labels[name] = row["kissat"]
        row["copied_as"] = name
    (args.out / "labels.json").write_text(
        json.dumps(
            {
                "labelled_by": "kissat sc2023, agreeing with baseline EasySAT",
                "window_cpu_seconds": [args.min_seconds, args.max_seconds],
                "labels": labels,
            },
            indent=1,
        )
    )
    (args.out / "screening.json").write_text(json.dumps(report, indent=1))

    print(f"\nKept {len(selected)} instances in {args.out}:")
    by_family = Counter((fam, row["kissat"]) for fam, _, row in selected)
    for fam in sorted({f for f, _ in by_family}):
        print(
            f"  {fam:28s} SAT {by_family[(fam, 'SAT')]:3d}  "
            f"UNSAT {by_family[(fam, 'UNSAT')]:3d}"
        )
    dropped = Counter(r["kept"] for r in report if r["kept"] != "yes")
    print("Dropped:", dict(dropped))
