import traceback
from typing import Any

import numpy as np

from ..fitness import is_better, worst_fitness
from ..llm import LLM
from ..method import Method
from ..problem import Problem
from ..solution import Solution


class ModularEA(Method):
    """(1+1) EA over the components of a modular solution (AutoSAT_EA).

    Implements Algorithm 3 of Sun et al. (2024), "AutoSAT: Automatically
    Optimize SAT Solvers via Large Language Models": each iteration samples
    l ~ Bin(n, p) of the n components (resampling l = 0, which would be a
    wasted LLM call), asks the LLM to rewrite only those, replaces them in the
    parent, and keeps the child unless the parent is strictly better
    (respecting the problem's ``minimisation``).

    The problem must provide ``components`` (list of component names) and
    ``merge_components(parent_code, child_code, names)``, which returns the
    parent code with the named components taken from the child and raises
    ``ValueError`` if that is not possible. See ``AutoSAT`` for an example.
    """

    def __init__(
        self,
        llm: LLM,
        budget,
        name="ModularEA",
        initial_solution=None,
        mutation_rate=None,
        role_prompt=None,
    ):
        """
        Args:
            llm (LLM): LLM instance to be used.
            budget (int): Number of evaluations, including the initial one.
            name (str): Name of the method.
            initial_solution (Solution | str, optional): Starting parent, e.g.
                the problem's baseline. If omitted the LLM writes one.
            mutation_rate (float, optional): Per-component probability p.
                Defaults to 1/n.
            role_prompt (str, optional): Role prepended to every prompt.
                Defaults to the problem's ``role_prompt`` attribute, if any.
        """
        super().__init__(llm, budget, name)
        self.initial_solution = initial_solution
        self.mutation_rate = mutation_rate
        self.role_prompt = role_prompt

    def __call__(self, problem: Problem):
        if not hasattr(problem, "components") or not hasattr(
            problem, "merge_components"
        ):
            raise TypeError(
                f"{type(problem).__name__} does not define components and "
                "merge_components, which ModularEA requires."
            )
        components = list(problem.components)
        minimisation = bool(getattr(problem, "minimisation", False))
        p = self.mutation_rate or 1 / len(components)
        # Derived from the global seed that Experiment sets for each run.
        rng = np.random.default_rng(np.random.randint(2**31))
        role = (
            self.role_prompt
            if self.role_prompt is not None
            else getattr(problem, "role_prompt", "")
        )

        parent = self._initial(problem, role, minimisation)
        for generation in range(1, self.budget):
            n_mutate = 0
            while n_mutate == 0:
                n_mutate = rng.binomial(len(components), p)
            chosen = [
                components[i]
                for i in sorted(rng.choice(len(components), n_mutate, replace=False))
            ]
            child = self._mutate(problem, role, parent, chosen, generation)
            # The paper's f(A') <= f*: ties go to the child.
            if not is_better(parent.fitness, child.fitness, minimisation):
                parent = child
        return parent

    def _initial(self, problem, role, minimisation):
        if self.initial_solution is None:
            prompt = role + problem.get_prompt()
            try:
                solution = self.llm.sample_solution(
                    [{"role": "user", "content": prompt}]
                )
            except Exception:
                solution = Solution(code="", name="InitialSolution")
                solution.set_scores(worst_fitness(minimisation), traceback.format_exc())
                return solution
        elif isinstance(self.initial_solution, str):
            solution = Solution(code=self.initial_solution, name="InitialSolution")
        else:
            seed = self.initial_solution
            solution = Solution(
                code=seed.code, name=seed.name, description=seed.description
            )
        solution.generation = 0
        solution.task_prompt = problem.task_prompt
        return problem(solution)

    def _mutate(self, problem, role, parent, chosen, generation):
        names = ", ".join(chosen)
        prompt = (
            f"{role}{problem.task_prompt}\n"
            f"The current solution (fitness {parent.fitness}) is:\n"
            f"```\n{parent.code}\n```\n"
            f"Feedback from its evaluation:\n{parent.feedback}\n\n"
            f"Rewrite only the following function(s): {names}. Keep every "
            "other function exactly as it is; only your changes to the "
            f"listed function(s) will be used.\n{problem.format_prompt}"
        )
        try:
            child = self.llm.sample_solution(
                [{"role": "user", "content": prompt}], parent_ids=[parent.id]
            )
        except Exception:
            child = Solution(code="", parent_ids=[parent.id])
        child.generation = generation
        child.operator = f"rewrite: {names}"
        child.task_prompt = problem.task_prompt
        child.add_metadata("mutated_components", chosen)
        try:
            child.code = problem.merge_components(parent.code, child.code, chosen)
        except ValueError:
            # Leave the raw answer so the problem's evaluation reports why it
            # is invalid; this still counts as an evaluation.
            pass
        return problem(child)

    def to_dict(self):
        return {
            "method_name": self.name if self.name is not None else "ModularEA",
            "budget": self.budget,
            "mutation_rate": self.mutation_rate,
            "role_prompt": self.role_prompt,
            "initial_solution": (
                self.initial_solution.name
                if isinstance(self.initial_solution, Solution)
                else self.initial_solution is not None
            ),
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "name": "ModularEA",
            "source": "https://github.com/XAI-liacs/BLADE/blob/main/iohblade/methods/modular_ea.py",
            "config": {
                "budget": self.budget,
                "mutation_rate": self.mutation_rate,
                "role_prompt": self.role_prompt,
            },
        }
