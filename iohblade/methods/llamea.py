import math

from llamea import LLaMEA as LLAMEA_Algorithm

from ..llm import LLM
from ..method import Method
from ..problem import Problem
from ..solution import Solution

# We import the LLaMEA algorithm directly from the pypi package. This has the advantage that we can easily get the latest version.


class LLaMEA(Method):
    def __init__(
        self,
        llm: LLM,
        budget: int,
        name="LLaMEA",
        initial_solutions=None,
        role_prompt=None,
        **kwargs,
    ):
        """
        Initializes the LLaMEA algorithm within the benchmarking framework.

        Args:
            problem (Problem): The problem instance to optimize.
            llm (LLM): The LLM instance to use for solution generation.
            budget (int): The maximum number of evaluations.
            name (str): The name of the method.
            initial_solutions (list, optional): Solutions (or code strings) to
                seed the first parent population with, e.g. a known baseline.
                They are evaluated before evolution starts and count towards
                the budget; LLaMEA generates the remaining parents as usual.
            role_prompt (str, optional): Role prepended to every prompt.
                Defaults to the problem's ``role_prompt`` attribute if it has
                one, otherwise a generic Python programmer role.
            kwargs: Additional arguments for configuring LLaMEA.
        """
        super().__init__(llm, budget, name)
        if initial_solutions and kwargs.get("evaluate_population"):
            raise ValueError(
                "initial_solutions is not supported with evaluate_population."
            )
        self.initial_solutions = list(initial_solutions or [])
        self.role_prompt = role_prompt
        self.kwargs = kwargs

    def __call__(self, problem: Problem):
        """
        Executes the evolutionary search process via LLaMEA.

        Returns:
            Solution: The best solution found.
        """
        self.llamea_instance = LLAMEA_Algorithm(
            f=problem,  # Ensure evaluation integrates with our framework
            llm=self.llm,
            role_prompt=self._resolve_role_prompt(problem),
            task_prompt=problem.task_prompt,
            example_prompt=problem.example_prompt,
            output_format_prompt=problem.format_prompt,
            log=None,  # We do not use the LLaMEA native logger, we use the experiment logger instead which is attached on problem level.
            budget=self.budget,
            max_workers=1,  # We do not use parallelization, as it is not supported in combination with the BLADE parrallelization.
            **self.kwargs,
        )
        # LLaMEA's initialisation only samples n_parents minus the existing
        # population, so evaluated seeds become parents without LLM calls.
        for seed in self.initial_solutions:
            individual = self._fresh_solution(seed)
            individual.task_prompt = problem.task_prompt
            individual = self.llamea_instance.evaluate_fitness(individual)
            if math.isnan(individual.fitness):
                individual.fitness = self.llamea_instance.worst_value
            self.llamea_instance.population.append(individual)
        return self.llamea_instance.run()

    def _resolve_role_prompt(self, problem):
        if self.role_prompt is not None:
            return self.role_prompt
        return getattr(
            problem, "role_prompt", "You are an excellent Python programmer."
        )

    @staticmethod
    def _fresh_solution(seed):
        """Copy a seed into a new Solution so each run gets its own id."""
        if isinstance(seed, str):
            return Solution(code=seed, name="InitialSolution", generation=0)
        return Solution(
            code=seed.code,
            name=seed.name,
            description=seed.description,
            generation=0,
        )

    def to_dict(self):
        """
        Returns a dictionary representation of the method including all parameters.

        Returns:
            dict: Dictionary representation of the method.
        """
        return {
            "method_name": self.name if self.name != None else "LLaMEA",
            "budget": self.budget,
            "role_prompt": self.role_prompt,
            "initial_solutions": [
                self._fresh_solution(s).name for s in self.initial_solutions
            ],
            "kwargs": self.kwargs,
        }
