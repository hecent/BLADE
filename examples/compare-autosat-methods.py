"""Compare LLM search methods on AutoSAT, several seeds each.

Every method starts from EasySAT's own heuristics (except random search,
the control, which samples fresh rewrites) and gets the same budget:

    autosat-ea        ModularEA, the AutoSAT paper's (1+1) EA: each step
                      rewrites l ~ Bin(9, 1/9) randomly chosen functions
    llamea-1+1        LLaMEA (1+1), free-form: the LLM may change anything
    llamea-1+1-small  LLaMEA (1+1) told to change only one or two functions
    llamea-4+8        LLaMEA (4+8), population-based
    random            RandomSearch: independent samples, no selection

    uv run python examples/compare-autosat-methods.py \\
        --instances cnf_tests/autosat-small --runs 5 --budget 50

Each run solves its training instances in parallel, so the experiment uses
about n_jobs x n_workers cores; check `nproc` and set --n-jobs to fit.
Results go to results/compare-<instances folder>[-<tag>]/; comparison.json there
records the settings for the analysis step.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from iohblade.benchmarks.sat import CPP_CODE_PATTERN, AutoSAT
from iohblade.experiment import Experiment
from iohblade.llm import Gemini_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import LLaMEA, ModularEA, RandomSearch
from iohblade.solution import Solution

FREE_PROMPT = (
    "Rewrite one or more of the nine heuristic functions to make the solver "
    "faster on these instances, keeping it correct."
)
SMALL_PROMPT = (
    "Change only one or two of the nine heuristic functions to make the "
    "solver faster on these instances, keeping every other function exactly "
    "as it is and the solver correct."
)
MAX_FAILED_CALLS = 5


class GuardedGemini(Gemini_LLM):
    """Gemini that ends the experiment after repeated failed calls.

    The search methods catch a failed LLM call and score it as an empty,
    invalid candidate, which still uses up budget. An account problem
    (e.g. HTTP 402 Payment Required) would then silently fill every run
    with empty candidates, so after MAX_FAILED_CALLS failures in a row the
    whole process stops: all runs share the account.
    """

    def query(self, session, **kwargs):
        try:
            message = super().query(session, **kwargs)
        except Exception as e:
            self._failed_calls = getattr(self, "_failed_calls", 0) + 1
            if self._failed_calls >= MAX_FAILED_CALLS:
                print(
                    f"STOPPING: {self._failed_calls} LLM calls in a row failed. "
                    f"Last error: {e!r}",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(3)
            raise
        self._failed_calls = 0
        return message


METHODS = ("autosat-ea", "llamea-1+1", "llamea-1+1-small", "llamea-4+8", "random")


def make_method(key, llm, budget, baseline):
    if key == "autosat-ea":
        return ModularEA(
            llm, budget=budget, name="AutoSAT-EA", initial_solution=baseline
        )
    if key == "random":
        return RandomSearch(llm, budget=budget, name="RandomSearch")
    parents, offspring, prompt = {
        "llamea-1+1": (1, 1, FREE_PROMPT),
        "llamea-1+1-small": (1, 1, SMALL_PROMPT),
        "llamea-4+8": (4, 8, FREE_PROMPT),
    }[key]
    return LLaMEA(
        llm,
        budget=budget,
        name={
            "llamea-1+1": "LLaMEA-1+1",
            "llamea-1+1-small": "LLaMEA-1+1-small",
            "llamea-4+8": "LLaMEA-4+8",
        }[key],
        initial_solutions=[baseline],
        # LLaMEA >= 1.4 takes operators; a string is a one-parent mutation.
        operators=[prompt],
        n_parents=parents,
        n_offspring=offspring,
        elitism=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--instances", type=Path, default=Path("cnf_tests/autosat-small")
    )
    parser.add_argument("--timeout", type=int, default=60, help="CPU s/instance")
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--runs", type=int, default=5, help="seeds per method")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--n-jobs", type=int, default=4, help="runs at once")
    parser.add_argument(
        "--workers", type=int, default=None, help="instances at once per run"
    )
    parser.add_argument(
        "--tag", default="", help="suffix for the results folder, e.g. flash"
    )
    parser.add_argument("--test-fraction", type=float, default=0.4)
    parser.add_argument("--split-seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    probe = AutoSAT(
        instances=str(args.instances),
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
    )
    workers = args.workers or len(probe.training_instances)
    problem = AutoSAT(
        instances=str(args.instances),
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
        timeout=args.timeout,
        n_workers=workers,
        name=f"AutoSAT-{args.instances.name}",
    )
    cores = args.n_jobs * workers
    print(
        f"{problem.name}: {len(problem.training_instances)} train / "
        f"{len(problem.test_instances)} test instances; "
        f"{len(args.methods)} methods x {args.runs} seeds x {args.budget} "
        f"evaluations; about {cores} cores ({os.cpu_count()} on this machine)"
    )
    if cores > (os.cpu_count() or cores):
        print("Warning: more solver processes than cores; timings will be noisy.")

    llm = GuardedGemini(
        os.getenv("GEMINI_API_KEY"), args.model, code_pattern=CPP_CODE_PATTERN
    )
    baseline = Solution(
        code=problem.baseline_heuristics,
        name="EasySAT",
        description="Baseline EasySAT heuristics.",
    )
    methods = [make_method(k, llm, args.budget, baseline) for k in args.methods]

    tag = f"-{args.tag}" if args.tag else ""
    out = Path("results") / f"compare-{args.instances.name}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            | {"workers": workers, "problem": problem.to_dict()},
            indent=1,
        )
    )
    Experiment(
        methods=methods,
        problems=[problem],
        runs=args.runs,
        budget=args.budget,
        show_stdout=True,
        exp_logger=ExperimentLogger(str(out)),
        n_jobs=args.n_jobs,
    )()
