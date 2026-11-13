"""Watch AutoSAT speed up EasySAT on a single instance.

Runs AutoSAT-EA (the paper's (1+1) EA) from EasySAT's own heuristics on one
CNF instance, then times the baseline, the best evolved solver and Kissat
several times each on that instance and prints the speed-up:

    uv run python examples/demo-autosat-single.py --instance path/to.cnf

Pick an instance the baseline solves in roughly 10-60 s: fast enough for
many evaluations, slow enough that a speed-up is clearly above timing noise.
Kissat (tools/kissat-sc2023/build/kissat, if built) labels the instance so
UNSAT answers are verified, and is the reference in the final comparison.
Tuning on one instance overfits by design; --check-instances times the
solvers on other instances too, to see whether the gain carries over.
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from iohblade.benchmarks.sat import CPP_CODE_PATTERN, AutoSAT
from iohblade.experiment import Experiment
from iohblade.llm import Gemini_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import ModularEA
from iohblade.solution import Solution

KISSAT = Path("tools/kissat-sc2023/build/kissat")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=120, help="CPU s/run")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5, help="final timings")
    parser.add_argument("--check-instances", type=Path, nargs="*", default=[])
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    return parser.parse_args()


def time_solver(problem, binary, instance, repeats):
    """Run ``binary`` ``repeats`` times in parallel; return the CPU times
    (None for a run that did not finish correctly) and the statuses."""
    with ThreadPoolExecutor(repeats) as pool:
        runs = list(pool.map(lambda _: problem._run(binary, instance), range(repeats)))
    times = [r["cpu"] if r["status"] in ("SAT", "UNSAT") else None for r in runs]
    return times, [r["status"] for r in runs]


def summary(times):
    done = [t for t in times if t is not None]
    if len(done) < len(times):
        return None, f"{len(times) - len(done)}/{len(times)} runs unsolved"
    return statistics.median(done), (
        f"median {statistics.median(done):7.2f} s  "
        f"(min {min(done):.2f}, max {max(done):.2f})"
    )


def compare(problem, solvers, instance, repeats):
    print(f"\n{Path(instance).name}, {repeats} runs each, CPU time:")
    medians = {}
    for label, binary in solvers.items():
        times, statuses = time_solver(problem, binary, str(instance), repeats)
        medians[label], text = summary(times)
        print(f"  {label:22s} {text}  [{statuses[0]}]")
    base, best = medians.get("EasySAT (baseline)"), medians.get("AutoSAT best")
    if base and best:
        print(f"  speed-up of AutoSAT best over EasySAT: {base / best:.2f}x")


if __name__ == "__main__":
    args = parse_args()
    instance = args.instance.resolve()
    kissat = KISSAT.resolve() if KISSAT.exists() else None

    # Label the instance with Kissat so UNSAT answers can be verified.
    expected = {}
    if kissat:
        probe = AutoSAT([instance], timeout=args.timeout)
        label = probe._run(kissat, str(instance))["status"]
        if label in ("SAT", "UNSAT"):
            expected[str(instance)] = label
        print(f"Kissat says {instance.name} is {label}")

    problem = AutoSAT(
        [instance],
        expected=expected,
        timeout=args.timeout,
        n_workers=1,
        name=f"AutoSAT-demo-{instance.stem[:40]}",
    )
    baseline = Solution(
        code=problem.baseline_heuristics,
        name="EasySAT",
        description="Baseline EasySAT heuristics.",
    )
    llm = Gemini_LLM(
        os.getenv("GEMINI_API_KEY"), args.model, code_pattern=CPP_CODE_PATTERN
    )
    method = ModularEA(
        llm, budget=args.budget, name="AutoSAT-EA", initial_solution=baseline
    )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = Path("results") / f"{problem.name}-{stamp}"
    log_dir.parent.mkdir(exist_ok=True)
    Experiment(
        methods=[method],
        problems=[problem],
        runs=1,
        budget=args.budget,
        show_stdout=True,
        exp_logger=ExperimentLogger(str(log_dir)),
        n_jobs=1,
    )()

    # The search, evaluation by evaluation.
    log = next(log_dir.glob("run-*/log.jsonl"))
    rows = [json.loads(line) for line in open(log)]
    # Repeated runs of one solver vary by about 2%, so only a gain of more
    # than NOISE over the best so far is marked as a real improvement.
    noise = 0.03
    print(f"\nSearch ({len(rows)} evaluations, CPU s on {instance.name}):")
    base_cpu = -float(rows[0]["fitness"])
    best_cpu = base_cpu
    for i, r in enumerate(rows):
        fit = float(r["fitness"])
        changed = ", ".join(r.get("metadata", {}).get("mutated_components", []))
        if fit == float("-inf"):
            reason = (r.get("feedback") or "").splitlines()[:1]
            print(f"  {i:3d}    fail          {changed}: {''.join(reason)[:60]}")
            continue
        cpu = -fit
        mark = "*" if cpu < best_cpu * (1 - noise) else " "
        best_cpu = min(best_cpu, cpu)
        delta = (cpu / base_cpu - 1) * 100
        print(f"  {i:3d} {cpu:7.2f} {delta:+6.1f}% {mark} {changed or 'baseline'}")
    best = max(rows, key=lambda r: float(r["fitness"]))
    print(
        f"  (% = against the baseline; * = more than {noise:.0%} better than "
        f"the best so far; best is evaluation {rows.index(best)})"
    )

    # Final timing: baseline vs best vs Kissat, several runs each.
    with tempfile.TemporaryDirectory() as d:
        solvers = {}
        for label, code in (
            ("EasySAT (baseline)", problem.baseline_heuristics),
            ("AutoSAT best", best["code"]),
        ):
            sub = Path(d) / label.split()[0]
            sub.mkdir()
            binary, err = problem._compile(code, sub)
            if err:
                raise RuntimeError(f"{label} failed to compile: {err}")
            solvers[label] = binary
        if kissat:
            solvers["Kissat sc2023"] = kissat
        for target in [instance, *args.check_instances]:
            compare(problem, solvers, target, args.repeats)
    print(f"\nLogs: {log_dir}")
