import os
import shutil
import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

from iohblade.experiment import Experiment
from iohblade.llm import LLM
from iohblade.loggers.base import ExperimentLogger
from iohblade.method import Method
from iohblade.methods.random_search import RandomSearch
from iohblade.problem import Problem
from iohblade.solution import Solution


@pytest.fixture
def cleanup_tmp_dir():
    # Creates a temporary directory for tests, yields its name, then cleans up
    dirname = "test_results"
    if not os.path.exists(dirname):
        os.mkdir(dirname)
    yield dirname
    # Cleanup
    if os.path.exists(dirname):
        shutil.rmtree(dirname)


def test_random_search_calls_llm():
    class DummyLLM(LLM):
        def _query(self, s):
            return "# Description: MyAlgo\n```python\nclass MyAlgo:\n  pass\n```"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    class DummyProblem:
        def get_prompt(self):
            return "some prompt"

        def __call__(self, sol):
            # Evaluate solution with random fitness
            sol.set_scores(42.0)
            return sol

    llm = DummyLLM(api_key="xxx")
    rs = RandomSearch(llm, budget=3, name="RS")
    dp = DummyProblem()
    best_sol = rs(dp)
    # The random search calls sample_solution a few times. We didn't fully mock it, but let's check:
    assert best_sol.fitness == 42.0
    assert "class MyAlgo" in best_sol.code


def test_experiment_hashes_method_as_id(cleanup_tmp_dir):
    class DummyLLM(LLM):
        def _query(self, s):
            return "# Description: MyAlgo\n```python\nclass MyAlgo:\n  pass\n```"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    class DummyProblem(Problem):
        def get_prompt(self):
            return "some prompt"

        def __call__(self, sol):
            # Evaluate solution with random fitness
            return self.evaluate

        def evaluate(self, solution: Solution):
            solution.set_scores(42.0)
            return solution

        def test(self, solution: Solution):
            return self.evaluate(solution)

        def to_dict(self):
            return super().to_dict()

        def get_config(self) -> dict[str, Any]:
            return {
                "name": "Dummy Prompt",
                "evaluator": "def f(x):\n\treturn 42.0",
                "minimisation": True,
            }

    class DummyMethod(Method):
        def __call__(self, problem):
            print("out")
            print("err", file=sys.stderr)
            return Solution()

        def to_dict(self):
            return {}

        def get_config(self) -> dict[str, Any]:
            return {}

    llm = DummyLLM("", "")
    method = DummyMethod(llm, 1, name="m")
    problem = DummyProblem(name="p")
    exp = Experiment(
        methods=[method],
        problems=[problem],
        log_stdout=True,
        exp_logger=ExperimentLogger(os.path.join(cleanup_tmp_dir, "exp")),
    )
    hash1 = exp._get_hash(problem.get_config())
    hash2 = exp._get_hash(problem.get_config())
    assert hash1 == hash2, "Hashes of same config files must match..."
    config = problem.get_config()
    config["prompt"] = "some prompt"
    hash3 = exp._get_hash(config)
    assert hash1 != hash3, "Hashes of different problem must differ..."
    print(hash1, hash2, hash3)


def test_llamea_initial_solutions_seed_the_population():
    from iohblade.methods.llamea import LLaMEA

    class CountingLLM(LLM):
        calls = 0

        def _query(self, s, **kwargs):
            CountingLLM.calls += 1
            return "# Description: LLM\n```python\nclass LLMAlgo:\n  pass\n```"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    class ScoringProblem:
        task_prompt = "task"
        example_prompt = "example"
        format_prompt = "format"
        evaluated = []

        def __call__(self, sol, logger=None):
            ScoringProblem.evaluated.append(sol.name)
            sol.set_scores(10.0 if sol.name == "Baseline" else 1.0, "ok")
            return sol

    seed = Solution(code="class Baseline:\n  pass", name="Baseline")
    method = LLaMEA(
        CountingLLM(api_key="x", model="y"),
        budget=3,
        initial_solutions=[seed],
        n_parents=1,
        n_offspring=1,
        elitism=True,
    )
    best = method(ScoringProblem())

    assert ScoringProblem.evaluated[0] == "Baseline"
    assert ScoringProblem.evaluated.count("Baseline") == 1
    assert best.name == "Baseline" and best.fitness == 10.0
    # The seed counts towards the budget, so only two LLM calls remain.
    assert CountingLLM.calls == 2
    assert seed.fitness != 10.0  # the caller's Solution is not mutated
    assert method.to_dict()["initial_solutions"] == ["Baseline"]


def test_llamea_initial_solutions_reject_evaluate_population():
    from iohblade.methods.llamea import LLaMEA

    with pytest.raises(ValueError):
        LLaMEA(
            MagicMock(),
            budget=3,
            initial_solutions=["code"],
            evaluate_population=True,
        )
