import os
from pathlib import Path

from iohblade.benchmarks.sat import CPP_CODE_PATTERN, AutoSAT
from iohblade.benchmarks.sat.sat_utils import random_3sat, write_dimacs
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
    probe = AutoSAT(paths, timeout=timeout)
    sol = probe.evaluate(Solution(code=probe.baseline_heuristics))
    print("Baseline EasySAT:", sol.feedback)
    expected = {}
    for path, run in zip(paths, sol.metadata["instances"]):
        expected[str(path)] = (
            run["status"] if run["status"] in ("SAT", "UNSAT") else None
        )
    return expected


if __name__ == "__main__":
    timeout = 60
    paths = make_instances(Path("results/autosat_instances"))
    expected = label_with_baseline(paths, timeout)
    # Every other instance goes to the held-out test set.
    problem = AutoSAT(
        train_instances=paths[0::2],
        test_instances=paths[1::2],
        expected=expected,
        timeout=timeout,
        n_workers=4,
    )

    api_key = os.getenv("GEMINI_API_KEY")
    llm = Gemini_LLM(api_key, "gemini-3.5-flash-lite", code_pattern=CPP_CODE_PATTERN)
    budget = 10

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
        budget=budget,
        name="LLaMEA-1+1",
        initial_solutions=[baseline],
        mutation_prompts=[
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
        budget=budget,
        name="AutoSAT-EA",
        initial_solution=baseline,
    )

    os.makedirs("results", exist_ok=True)
    logger = ExperimentLogger(f"results/{problem.name}")
    experiment = Experiment(
        methods=[llamea, autosat_ea],
        problems=[problem],
        runs=1,
        budget=budget,
        show_stdout=True,
        exp_logger=logger,
        n_jobs=1,
    )
    experiment()
