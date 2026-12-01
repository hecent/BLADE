import os
import shutil
import sys
from typing import Any
from unittest.mock import MagicMock

import numpy as np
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


def test_llamea_role_prompt_resolution():
    from iohblade.methods.llamea import LLaMEA

    class WithRole:
        role_prompt = "problem role"

    class WithoutRole:
        pass

    method = LLaMEA(MagicMock(), budget=1)
    assert method._resolve_role_prompt(WithRole()) == "problem role"
    assert "Python" in method._resolve_role_prompt(WithoutRole())
    explicit = LLaMEA(MagicMock(), budget=1, role_prompt="explicit")
    assert explicit._resolve_role_prompt(WithRole()) == "explicit"


class ToyModularProblem:
    """Three integer components; fitness is their sum."""

    components = ["a", "b", "c"]
    role_prompt = "toy role\n"
    task_prompt = "task"
    example_prompt = "example"
    format_prompt = "format"

    def __init__(self):
        self.evaluated = []

    @staticmethod
    def parse(code):
        return dict(kv.split("=") for kv in code.split(";") if "=" in kv)

    def get_prompt(self):
        return self.task_prompt + self.example_prompt + self.format_prompt

    def merge_components(self, parent_code, child_code, names):
        parent, child = self.parse(parent_code), self.parse(child_code)
        if any(n not in child for n in names):
            raise ValueError("missing component")
        parent.update({n: child[n] for n in names})
        return ";".join(f"{k}={parent[k]}" for k in self.components)

    def __call__(self, sol, logger=None):
        values = self.parse(sol.code)
        if sorted(values) != self.components:
            sol.set_scores(-float("inf"), "invalid")
        else:
            sol.set_scores(float(sum(int(v) for v in values.values())), "ok")
        self.evaluated.append(sol)
        return sol


def make_toy_llm(reply):
    class ToyLLM(LLM):
        prompts = []

        def _query(self, s, **kwargs):
            ToyLLM.prompts.append(s[-1]["content"])
            return f"# Description: toy\n```python\n{reply}\n```"

        def get_config(self) -> list[dict[str, Any]]:
            return [{}]

    return ToyLLM(api_key="x", model="y")


def test_modular_ea_only_changes_chosen_components():
    from iohblade.methods import ModularEA

    np.random.seed(1)
    problem = ToyModularProblem()
    llm = make_toy_llm("a=5;b=5;c=5")
    seed = Solution(code="a=1;b=1;c=1", name="Baseline")
    best = ModularEA(llm, budget=6, initial_solution=seed)(problem)

    assert len(problem.evaluated) == 6  # the seed counts towards the budget
    assert problem.evaluated[0].name == "Baseline"
    by_id = {s.id: s for s in problem.evaluated}
    for child in problem.evaluated[1:]:
        parent = by_id[child.parent_ids[0]]
        chosen = child.metadata["mutated_components"]
        assert 1 <= len(chosen) <= 3
        for comp in problem.components:
            expected = "5" if comp in chosen else problem.parse(parent.code)[comp]
            assert problem.parse(child.code)[comp] == expected
    # Every child is at least as good, so the last one is returned.
    assert best is problem.evaluated[-1]
    assert all(p.startswith("toy role\ntask") for p in llm.prompts)


def test_modular_ea_rejects_worse_children():
    from iohblade.methods import ModularEA

    np.random.seed(2)
    problem = ToyModularProblem()
    best = ModularEA(
        make_toy_llm("a=0;b=0;c=0"),
        budget=5,
        initial_solution="a=3;b=3;c=3",
    )(problem)
    assert best is problem.evaluated[0] and best.fitness == 9
    assert all(s.parent_ids == [best.id] for s in problem.evaluated[1:])


def test_modular_ea_invalid_answer_is_still_evaluated():
    from iohblade.methods import ModularEA

    np.random.seed(3)
    problem = ToyModularProblem()
    best = ModularEA(
        make_toy_llm("nonsense"), budget=3, initial_solution="a=1;b=1;c=1"
    )(problem)
    assert len(problem.evaluated) == 3
    assert all(s.fitness == -float("inf") for s in problem.evaluated[1:])
    assert best.fitness == 3


def test_modular_ea_binomial_number_of_components():
    from iohblade.methods import ModularEA

    np.random.seed(4)
    problem = ToyModularProblem()
    problem.components = [f"x{i}" for i in range(9)]
    seed = ";".join(f"{c}=0" for c in problem.components)
    reply = ";".join(f"{c}=1" for c in problem.components)
    ModularEA(make_toy_llm(reply), budget=801, initial_solution=seed)(problem)

    counts = [len(s.metadata["mutated_components"]) for s in problem.evaluated[1:]]
    # Bin(9, 1/9) conditioned on l >= 1 has mean 1 / (1 - (8/9)^9) ~ 1.53.
    assert min(counts) == 1
    assert 1.4 < np.mean(counts) < 1.66
    assert sum(c >= 2 for c in counts) > 100


def test_modular_ea_requires_component_interface():
    from iohblade.methods import ModularEA

    class PlainProblem:
        pass

    with pytest.raises(TypeError, match="components"):
        ModularEA(make_toy_llm(""), budget=2)(PlainProblem())


def test_modular_ea_respects_minimisation():
    from iohblade.methods import ModularEA

    np.random.seed(5)
    problem = ToyModularProblem()
    problem.minimisation = True
    # Every rewrite lowers the sum, which is better when minimising.
    best = ModularEA(
        make_toy_llm("a=0;b=0;c=0"), budget=5, initial_solution="a=3;b=3;c=3"
    )(problem)
    assert best is problem.evaluated[-1] and best.fitness < 9
