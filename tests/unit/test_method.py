from unittest.mock import MagicMock

import pytest

from iohblade.llm import LLM
from iohblade.method import Method
from iohblade.methods.random_search import RandomSearch
from iohblade.solution import Solution


def test_random_search_calls_llm():
    class DummyLLM(LLM):
        def _query(self, s):
            return "# Description: MyAlgo\n```python\nclass MyAlgo:\n  pass\n```"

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


def test_llamea_initial_solutions_seed_the_population():
    from iohblade.methods.llamea import LLaMEA

    class CountingLLM(LLM):
        calls = 0

        def _query(self, s, **kwargs):
            CountingLLM.calls += 1
            return "# Description: LLM\n```python\nclass LLMAlgo:\n  pass\n```"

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
