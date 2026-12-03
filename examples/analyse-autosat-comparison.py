"""Summarise an AutoSAT method comparison (examples/compare-autosat-methods.py).

For every run it reads the log, then evaluates the run's best solver on the
held-out test instances; the baseline and Kissat are timed on the same
instances. It prints a per-method summary (median and range over seeds)
and writes summary.json, runs.csv and convergence.png to the results
folder:

    uv run python examples/analyse-autosat-comparison.py \\
        results/compare-autosat-quick

Speed-up is the baseline's PAR-2 divided by the solver's PAR-2 (> 1 is
faster). Single timings vary by a few percent, so treat differences below
about 5% as noise.
"""

import argparse
import csv
import json
import statistics
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from iohblade.benchmarks.sat import AutoSAT
from iohblade.benchmarks.sat.sat_utils import (
    HeuristicsError,
    extract_functions,
    normalize_region,
    par2,
)
from iohblade.solution import Solution

KISSAT = Path("tools/kissat-sc2023/build/kissat")


def outcome(row):
    feedback = row.get("feedback") or ""
    if feedback.startswith("PAR-2"):
        return "valid"
    if feedback.startswith("Compilation failed"):
        return "compile error"
    if feedback.startswith("Invalid heuristics") or feedback.startswith("No code"):
        return "invalid code"
    if "failed on" in feedback:
        return "wrong answer or crash"
    return "other failure"


def functions_changed(code, baseline):
    try:
        funcs = extract_functions(normalize_region(code))
    except HeuristicsError:
        return None
    return sum(
        " ".join(funcs[name].split()) != " ".join(baseline[name].split())
        for name in baseline
    )


def read_run(log_path, baseline_funcs):
    rows = [json.loads(line) for line in open(log_path)]
    fitness = [float(r["fitness"]) for r in rows]
    best_so_far, best = [], float("-inf")
    for f in fitness:
        best = max(best, f)
        best_so_far.append(-best if best != float("-inf") else None)
    best_row = max(rows, key=lambda r: float(r["fitness"]))
    outcomes = defaultdict(int)
    for r in rows:
        outcomes[outcome(r)] += 1
    changed = [functions_changed(r["code"], baseline_funcs) for r in rows[1:]]
    changed = [c for c in changed if c is not None]
    return {
        "evaluations": len(rows),
        "train_par2_start": -fitness[0] if fitness[0] != float("-inf") else None,
        "train_par2_best": -float(best_row["fitness"]),
        "best_eval": rows.index(best_row),
        "best_description": best_row.get("description", ""),
        "best_code": best_row["code"],
        "outcomes": dict(outcomes),
        "mean_functions_changed": statistics.mean(changed) if changed else None,
        "best_so_far": best_so_far,
    }


def retime(problem, code, label, repeats):
    """Median PAR-2 and solved count of ``code`` over ``repeats`` timings on
    the training and on the test instances (None if any timing failed).

    Re-timing in a quiet phase avoids the noise of the search itself, where
    many solvers ran at once."""
    result = {}
    for split, run in (("train", problem.evaluate), ("test", problem.test)):
        scores, solved = [], []
        for _ in range(repeats):
            sol = run(Solution(code=code, name=label))
            if sol.fitness == float("-inf"):
                scores = None
                result[f"{split}_feedback"] = sol.feedback
                break
            scores.append(-sol.fitness)
            inst = sol.metadata.get("instances") or []
            solved.append(sum(r["status"] in ("SAT", "UNSAT") for r in inst))
        result[f"{split}_par2"] = statistics.median(scores) if scores else None
        result[f"{split}_par2_all"] = scores
        result[f"{split}_solved"] = min(solved) if scores else None
    return result


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    return f"{statistics.median(values):.2f} " f"[{min(values):.2f}, {max(values):.2f}]"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="solvers timed at once; above 1 they slow each other down",
    )
    parser.add_argument("--repeats", type=int, default=3, help="timings per solver")
    parser.add_argument(
        "--include-unfinished",
        action="store_true",
        help="also analyse runs that have not finished (marked partial)",
    )
    args = parser.parse_args()

    settings = json.loads((args.results / "comparison.json").read_text())
    split = AutoSAT(
        instances=settings["instances"],
        test_fraction=settings["test_fraction"],
        split_seed=settings["split_seed"],
    )
    problem = AutoSAT(
        instances=settings["instances"],
        test_fraction=settings["test_fraction"],
        split_seed=settings["split_seed"],
        timeout=settings["timeout"],
        n_workers=max(len(split.training_instances), len(split.test_instances)),
    )
    baseline_funcs = extract_functions(problem.baseline_heuristics)

    # progress.json lists every run with its method, seed and end time;
    # unfinished runs are left out unless --include-unfinished is given.
    progress = json.loads((args.results / "progress.json").read_text())
    runs = []
    for entry in progress["runs"]:
        log = args.results / entry["log_dir"] / "log.jsonl"
        unfinished = entry.get("end_time") is None
        if not log.exists() or (unfinished and not args.include_unfinished):
            print(f"Skipping unfinished run {entry['log_dir']}")
            continue
        run = read_run(log, baseline_funcs)
        run.update(
            {
                "run": entry["log_dir"],
                "method": entry["method_name"],
                "seed": entry["seed"],
                "finished": not unfinished,
            }
        )
        runs.append(run)
    partial = [r for r in runs if not r["finished"]]
    if partial:
        print(
            f"Including {len(partial)} unfinished runs (as of their last "
            "evaluation); their method's numbers are not final."
        )
    if not runs:
        raise SystemExit(f"No run logs found under {args.results}")
    print(
        f"{len(runs)} runs; testing each best solver on "
        f"{len(problem.test_instances)} held-out instances"
    )

    base = retime(problem, problem.baseline_heuristics, "EasySAT", args.repeats)
    with ThreadPoolExecutor(args.jobs) as pool:
        timed = list(
            pool.map(
                lambda r: retime(problem, r["best_code"], r["run"], args.repeats),
                runs,
            )
        )
    for run, t in zip(runs, timed):
        run.update(t)
        for split in ("train", "test"):
            run[f"{split}_speedup"] = (
                base[f"{split}_par2"] / t[f"{split}_par2"]
                if t[f"{split}_par2"]
                else None
            )

    kissat = None
    if KISSAT.exists():
        with ThreadPoolExecutor(len(problem.test_instances)) as pool:
            ks = list(
                pool.map(
                    lambda p: problem._run(KISSAT.resolve(), p),
                    problem.test_instances,
                )
            )
        solved = [r["cpu"] if r["status"] in ("SAT", "UNSAT") else None for r in ks]
        kissat = {
            "test_par2": par2(solved, problem.timeout),
            "test_solved": sum(t is not None for t in solved),
        }

    by_method = defaultdict(list)
    for run in runs:
        by_method[run["method"]].append(run)
    n_test = len(problem.test_instances)
    print(
        f"\nBaseline EasySAT (median of {args.repeats}): train PAR-2 "
        f"{base['train_par2']:.2f} s, test PAR-2 {base['test_par2']:.2f} s, "
        f"solved {base['test_solved']}/{n_test} test instances"
    )
    noise = max(
        (max(v) - min(v)) / statistics.median(v)
        for v in (base["train_par2_all"], base["test_par2_all"])
        if v
    )
    print(
        f"Timing noise: repeated baseline timings differ by up to {noise:.0%}; "
        "treat speed-ups within that of 1.00 as no change."
    )
    if kissat:
        print(
            f"Kissat sc2023    test PAR-2 {kissat['test_par2']:.2f} s, "
            f"solved {kissat['test_solved']}/{n_test}"
        )
    print("\nPer method, median [min, max] over seeds:")
    summary = {}
    for method, rs in sorted(by_method.items()):
        total = defaultdict(int)
        for r in rs:
            for k, v in r["outcomes"].items():
                total[k] += v
        evals = sum(r["evaluations"] for r in rs)
        summary[method] = {
            "seeds": len(rs),
            "train_speedup": [r["train_speedup"] for r in rs],
            "test_speedup": [r["test_speedup"] for r in rs],
            "test_solved": [r["test_solved"] for r in rs],
            "valid_share": total["valid"] / evals,
            "outcomes": dict(total),
            "mean_functions_changed": [r["mean_functions_changed"] for r in rs],
        }
        tag = " (partial)" if any(not r["finished"] for r in rs) else ""
        print(
            f"  {method + tag:28s} seeds {len(rs)}  "
            f"train speed-up {spread([r['train_speedup'] for r in rs])}  "
            f"test speed-up {spread([r['test_speedup'] for r in rs])}  "
            f"valid {total['valid']}/{evals}  "
            f"functions changed {spread([r['mean_functions_changed'] for r in rs])}"
        )

    (args.results / "summary.json").write_text(
        json.dumps(
            {
                "settings": settings,
                "baseline_test": base,
                "kissat_test": kissat,
                "methods": summary,
                "runs": [
                    {k: v for k, v in r.items() if k not in ("best_code",)}
                    for r in runs
                ],
            },
            indent=1,
        )
    )
    with open(args.results / "runs.csv", "w", newline="") as f:
        fields = [
            "method",
            "seed",
            "run",
            "finished",
            "evaluations",
            "train_par2_start",
            "train_par2_best",
            "train_par2",
            "train_speedup",
            "best_eval",
            "test_par2",
            "test_solved",
            "test_speedup",
            "mean_functions_changed",
            "best_description",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for method, rs in sorted(by_method.items()):
            curves = [r["best_so_far"] for r in rs]
            length = min(len(c) for c in curves)
            med = [
                statistics.median(c[i] for c in curves if c[i] is not None)
                for i in range(length)
            ]
            line = ax.plot(range(length), med, label=f"{method} (median)")[0]
            for c in curves:
                ax.plot(range(len(c)), c, color=line.get_color(), alpha=0.25, lw=1)
        ax.set_xlabel("Evaluation")
        ax.set_ylabel("Best training PAR-2 so far (s), lower is better")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.results / "convergence.png", dpi=150)
        print(f"\nWrote summary.json, runs.csv and convergence.png to {args.results}")
    except ImportError:
        print(f"\nWrote summary.json and runs.csv to {args.results} (no matplotlib)")
