"""Reproduce AutoSAT (Sun et al., 2024) with BLADE.

Runs (1+1) LLaMEA and AutoSAT_EA, both starting from EasySAT's heuristics,
on a folder of CNF instances such as one family from the paper's datasets:

    uv run python examples/run-autosat.py --instances cnf_tests/SCPC

The folder may contain a labels.json with known SAT/UNSAT statuses (see
iohblade.benchmarks.sat.sat_utils.load_instance_folder); UNSAT answers on
unlabelled instances are accepted unverified. Without --instances, a quick
pilot on random 3-SAT labelled by the baseline solver is run instead.
"""

import argparse
import os
from pathlib import Path

from iohblade.benchmarks.sat import CPP_CODE_PATTERN, AutoSAT
from iohblade.benchmarks.sat.sat_utils import (
    load_instance_folder,
    random_3sat,
    write_dimacs,
)
from iohblade.experiment import Experiment
from iohblade.llm import Gemini_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import LLaMEA, ModularEA
from iohblade.solution import Solution


def make_instances(out_dir, sizes=(150, 175, 200, 225), seeds=range(5)):
    """Random 3-SAT at the phase transition (about half SAT, half UNSAT)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for n in sizes:
        for seed in seeds:
            path = out_dir / f"rand3sat_n{n}_s{seed}.cnf"
            if not path.exists():
                write_dimacs(path, n, random_3sat(n, seed))
            paths.append(path)
    return paths


def label_with_baseline(paths, timeout):
    """Use the baseline EasySAT as the oracle for each instance's status.

    SAT answers are still model-checked during labelling; instances the
    baseline cannot solve keep an unknown status (None).
    """
    probe = AutoSAT(paths, timeout=timeout, n_workers=len(paths))
    sol = probe.evaluate(Solution(code=probe.baseline_heuristics))
    print("Baseline EasySAT:", sol.feedback)
    expected = {}
    for path, run in zip(paths, sol.metadata["instances"]):
        expected[str(path)] = (
            run["status"] if run["status"] in ("SAT", "UNSAT") else None
        )
    return expected


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instances", type=Path, help="folder of .cnf files")
    parser.add_argument("--timeout", type=int, default=600, help="CPU s/instance")
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--runs", type=int, default=1, help="seeds per method")
    parser.add_argument("--test-fraction", type=float, default=0.4)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.instances:
        train, test, expected = load_instance_folder(
            args.instances, test_fraction=args.test_fraction
        )
        name = f"AutoSAT-{args.instances.name}"
    else:
        paths = make_instances(Path("results/autosat_instances"))
        expected = label_with_baseline(paths, args.timeout)
        train, test = paths[0::2], paths[1::2]
        name = "AutoSAT-random3sat"
    unlabelled = sum(expected.get(str(p)) is None for p in train + test)
    print(
        f"{name}: {len(train)} train / {len(test)} test instances, "
        f"{unlabelled} unlabelled, timeout {args.timeout} s"
    )
    # One worker per training instance, so an evaluation takes about one
    # timeout of wall-clock time; the two methods run in parallel.
    problem = AutoSAT(
        train_instances=train,
        test_instances=test,
        expected=expected,
        timeout=args.timeout,
        n_workers=len(train),
        name=name,
    )

    api_key = os.getenv("GEMINI_API_KEY")
    llm = Gemini_LLM(api_key, args.model, code_pattern=CPP_CODE_PATTERN)

    # Like the paper, both searches start from EasySAT's own heuristics;
    # this first evaluation counts towards the budget.
    baseline = Solution(
        code=problem.baseline_heuristics,
        name="EasySAT",
        description="Baseline EasySAT heuristics.",
    )
    # (1+1) LLaMEA: the LLM may rewrite any of the nine functions.
    llamea = LLaMEA(
        llm,
        budget=args.budget,
        name="LLaMEA-1+1",
        initial_solutions=[baseline],
        # LLaMEA >= 1.4 takes operators; a string is a one-parent mutation.
        operators=[
            "Rewrite one or more of the nine heuristic functions to make "
            "the solver faster on these instances, keeping it correct."
        ],
        n_parents=1,
        n_offspring=1,
        elitism=True,
    )
    # AutoSAT_EA (Algorithm 3 of the paper): each step rewrites only
    # l ~ Bin(9, 1/9) randomly chosen functions (l = 0 is resampled).
    autosat_ea = ModularEA(
        llm,
        budget=args.budget,
        name="AutoSAT-EA",
        initial_solution=baseline,
    )

    os.makedirs("results", exist_ok=True)
    logger = ExperimentLogger(f"results/{problem.name}")
    experiment = Experiment(
        methods=[llamea, autosat_ea],
        problems=[problem],
        runs=args.runs,
        budget=args.budget,
        show_stdout=True,
        exp_logger=logger,
        n_jobs=2,
    )
    experiment()
