import shutil
import stat

import numpy as np
import pytest

from iohblade.solution import Solution

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None, reason="g++ is required to build EasySAT"
)

from iohblade.benchmarks.sat import CPP_CODE_PATTERN, AutoSAT
from iohblade.benchmarks.sat.sat_utils import (
    BEGIN_MARKER,
    END_MARKER,
    HeuristicsError,
    check_model,
    extract_functions,
    get_region,
    merge_functions,
    normalize_region,
    par2,
    parse_dimacs,
    parse_solver_output,
    random_3sat,
    splice,
    write_dimacs,
)

# Random 3-SAT instances whose status is known and that EasySAT solves in
# well under a second (see test_easysat_template.py).
SAT_INSTANCE = (150, 3)
UNSAT_INSTANCE = (150, 0)


@pytest.fixture
def instances(tmp_path):
    paths = {}
    for status, (n, seed) in (("SAT", SAT_INSTANCE), ("UNSAT", UNSAT_INSTANCE)):
        path = tmp_path / f"{status.lower()}.cnf"
        write_dimacs(path, n, random_3sat(n, seed))
        paths[status] = path
    return paths


@pytest.fixture
def problem(instances):
    return AutoSAT(
        [instances["SAT"], instances["UNSAT"]],
        test_instances=[instances["UNSAT"]],
        expected={str(p): s for s, p in instances.items()},
        timeout=2,
        n_workers=2,
    )


def replace_function(region, name, body):
    """Return ``region`` with Solver::name's body replaced by ``body``."""
    funcs = extract_functions(region)
    src = funcs[name]
    header = src[: src.index("{")]
    return region.replace(src, header + "{\n" + body + "\n}")


def fake_solver(tmp_path, script):
    path = tmp_path / "fake_solver.sh"
    path.write_text("#!/bin/sh\n" + script + "\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


# --- sat_utils -----------------------------------------------------------


def test_par2_matches_paper_example():
    # Appendix B of the AutoSAT paper: T = 100, runtimes 80, 120, failed.
    assert par2([80, None, None], timeout=100) == pytest.approx(160)
    assert par2([80, 120, None], timeout=100) == pytest.approx(160)


def test_parse_dimacs_handles_comments_and_satlib_footer(tmp_path):
    path = tmp_path / "f.cnf"
    path.write_text("c comment\np cnf 3 2\n1 -3\n0\n2 3 0\n%\n0\n")
    assert parse_dimacs(path) == (3, [[1, -3], [2, 3]])


def test_parse_solver_output_and_check_model():
    status, model = parse_solver_output("s SATISFIABLE\nv 1 -2 3 0\n")
    assert status == "SAT"
    assert check_model([[1, -3], [-1, 2, 3], [-2, -3]], model)
    assert not check_model([[2]], model)
    assert not check_model([[1]], {1, -1})
    assert parse_solver_output("s UNSATISFIABLE\n") == ("UNSAT", None)
    assert parse_solver_output("garbage")[0] is None


def test_baseline_region_has_nine_functions(problem):
    assert len(extract_functions(problem.baseline_heuristics)) == 9


def test_splice_round_trip(problem):
    template = problem.sources["EasySAT.cpp"]
    spliced = splice(template, problem.baseline_heuristics)
    assert get_region(spliced).strip() == problem.baseline_heuristics.strip()


@pytest.mark.parametrize(
    "extra, message",
    [
        ("int helper() { return 1; }", "Only definitions of the Solver"),
        ("int counter = 0;", "global variables"),
        ("#include <cstdio>", "Preprocessor"),
        ("void Solver::decide2() {}", "not one of the heuristic functions"),
    ],
)
def test_extract_functions_rejects_extra_code(problem, extra, message):
    with pytest.raises(HeuristicsError, match=message):
        extract_functions(problem.baseline_heuristics + "\n" + extra + "\n")


def test_extract_functions_rejects_missing_and_duplicate(problem):
    region = problem.baseline_heuristics
    rephase = extract_functions(region)["rephase"]
    with pytest.raises(HeuristicsError, match="missing: rephase"):
        extract_functions(region.replace(rephase, ""))
    with pytest.raises(HeuristicsError, match="defined twice"):
        extract_functions(region + "\n" + rephase)


def test_extract_functions_rejects_printing_but_not_in_comments(problem):
    region = problem.baseline_heuristics
    commented = replace_function(region, "rephase", "    // printf here is fine")
    assert "rephase" in extract_functions(commented)
    printing = replace_function(region, "rephase", '    printf("s SATISFIABLE");')
    with pytest.raises(HeuristicsError, match="printf"):
        extract_functions(printing)


def test_cpp_code_pattern_extracts_format_example(problem):
    import re

    message = "# Description: x\n" + problem.example_prompt
    match = re.search(CPP_CODE_PATTERN, message, re.DOTALL | re.IGNORECASE)
    assert match and BEGIN_MARKER in match.group(1) and END_MARKER in match.group(1)
    # Models sometimes copy the ```python fence from LLaMEA's mutation prompt.
    mislabelled = message.replace("```cpp", "```python")
    match = re.search(CPP_CODE_PATTERN, mislabelled, re.DOTALL | re.IGNORECASE)
    assert match and BEGIN_MARKER in match.group(1)


# --- evaluation ----------------------------------------------------------


def test_baseline_solves_and_scores_minus_par2(problem):
    sol = problem.evaluate(Solution(code=problem.baseline_heuristics))
    assert np.isfinite(sol.fitness) and sol.fitness < 0
    assert "Solved 2/2" in sol.feedback
    statuses = {r["instance"]: r["status"] for r in sol.metadata["instances"]}
    assert statuses == {"sat.cnf": "SAT", "unsat.cnf": "UNSAT"}


def test_markers_and_code_block_wrapping_are_accepted(problem):
    code = f"{BEGIN_MARKER}\n{problem.baseline_heuristics}\n{END_MARKER}"
    assert np.isfinite(problem.evaluate(Solution(code=code)).fitness)


def test_test_uses_test_instances(problem):
    sol = problem.test(Solution(code=problem.baseline_heuristics))
    assert [r["instance"] for r in sol.metadata["instances"]] == ["unsat.cnf"]


def test_missing_code_block_feedback(problem):
    code = 'raise Exception("Could not extract generated code. ...")'
    sol = problem.evaluate(Solution(code=code))
    assert sol.fitness == -np.inf and "No code block" in sol.feedback


def test_invalid_heuristics_feedback(problem):
    sol = problem.evaluate(Solution(code="int x = 1;"))
    assert sol.fitness == -np.inf and "Invalid heuristics" in sol.feedback


def test_compile_error_feedback(problem):
    code = replace_function(problem.baseline_heuristics, "rephase", "    rephases =")
    sol = problem.evaluate(Solution(code=code))
    assert sol.fitness == -np.inf
    assert "Compilation failed" in sol.feedback and "error" in sol.feedback


def test_livelock_is_penalised_as_timeout(problem):
    # Restarting before every decision means the solver never progresses.
    code = replace_function(
        problem.baseline_heuristics, "restart_condition", "    return true;"
    )
    sol = problem.evaluate(Solution(code=code))
    assert sol.fitness == pytest.approx(-2 * problem.timeout)
    assert "Solved 0/2" in sol.feedback


def test_crashing_heuristic_scores_minus_inf(problem):
    code = replace_function(
        problem.baseline_heuristics,
        "bump_var",
        "    activity[var + 400000000] = 1;",
    )
    sol = problem.evaluate(Solution(code=code))
    assert sol.fitness == -np.inf and "crashed" in sol.feedback


def test_run_classifies_outcomes(problem, instances, tmp_path):
    sat, unsat = str(instances["SAT"]), str(instances["UNSAT"])
    cases = [
        ("echo 's UNSATISFIABLE'", sat, "WRONG", "expected SAT"),
        ("echo 's SATISFIABLE'; echo 'v 0'", sat, "WRONG", "invalid model"),
        ("kill -SEGV $$", sat, "CRASH", "SIGSEGV"),
        ("echo hello", sat, "CRASH", "no answer"),
        ("while :; do :; done", unsat, "TIMEOUT", "timeout"),
        ("echo 's UNSATISFIABLE'", unsat, "UNSAT", ""),
    ]
    for script, instance, status, detail in cases:
        result = problem._run(fake_solver(tmp_path, script), instance)
        assert result["status"] == status, script
        assert detail in result["detail"], script


def test_cpu_limit_is_enforced(problem, instances, tmp_path):
    result = problem._run(
        fake_solver(tmp_path, "while :; do :; done"), str(instances["SAT"])
    )
    assert result["status"] == "TIMEOUT"
    assert problem.timeout - 0.5 <= result["cpu"] <= problem.timeout + 1.5


def test_evaluation_through_blade_subprocess(problem):
    # Problem.__call__ pickles the problem into a fresh virtualenv.
    try:
        sol = problem(Solution(code=problem.baseline_heuristics))
    finally:
        problem.cleanup()
    assert np.isfinite(sol.fitness), sol.feedback
    assert "Solved 2/2" in sol.feedback


def test_to_dict(problem):
    d = problem.to_dict()
    assert d["timeout"] == 2 and d["n_train"] == 2 and d["n_test"] == 1
    assert len(d["template_sha256"]) == 12


def test_get_config(problem):
    config = problem.get_config()
    assert config["minimisation"] is False
    assert config["config"]["timeout"] == 2
    assert "_run" in config["evaluator"] and config["prompt"]


# --- ModularEA support ---------------------------------------------------


def test_merge_functions_takes_only_chosen_functions(problem):
    base = problem.baseline_heuristics
    child = replace_function(base, "rephase", "    rephases = 0;")
    child = replace_function(child, "reduce", "    reduces = 0;")
    merged = extract_functions(merge_functions(base, child, ["rephase"]))
    original = extract_functions(base)
    assert "rephases = 0;" in merged["rephase"]
    assert merged["reduce"] == original["reduce"]  # not chosen, so unchanged
    assert merged["bump_var"] == original["bump_var"]


def test_merge_functions_accepts_partial_answer_and_rejects_missing(problem):
    base = problem.baseline_heuristics
    partial = "void Solver::rephase() {\n    rephases = 0;\n}"
    merged = extract_functions(merge_functions(base, partial, ["rephase"]))
    assert len(merged) == 9 and "rephases = 0;" in merged["rephase"]
    with pytest.raises(HeuristicsError, match="missing: reduce"):
        merge_functions(base, partial, ["rephase", "reduce"])


def test_prompt_uses_cpp_role(problem):
    assert "C++" in problem.role_prompt and "Python" not in problem.role_prompt
    assert problem.get_prompt().startswith(problem.role_prompt)
    assert problem.components == [
        "restart",
        "restart_condition",
        "restart_condition_update",
        "reduce",
        "reduce_condition",
        "rephase",
        "rephase_condition",
        "bump_var",
        "bump_var_heuristic",
    ]


def test_modular_ea_on_autosat(instances):
    from iohblade.llm import LLM
    from iohblade.methods import ModularEA

    class RecordingAutoSAT(AutoSAT):
        # Evaluate in-process (skipping BLADE's virtualenv) and record calls.
        seen = []

        def __call__(self, solution, logger=None):
            self.seen.append(solution)
            return self.evaluate(solution)

    problem = RecordingAutoSAT(
        [instances["SAT"], instances["UNSAT"]],
        expected={str(p): s for s, p in instances.items()},
        timeout=2,
    )
    base = problem.baseline_heuristics
    # The reply edits two functions; only chosen ones may be merged in.
    reply = base.replace("rephase_limit += 8192", "rephase_limit += 4096")
    reply = reply.replace("reduce_limit += 512", "reduce_limit += 1024")

    class ScriptedLLM(LLM):
        def _query(self, s, **kwargs):
            return f"# Description: tweak\n```cpp\n{reply}\n```"

        def get_config(self):
            return [{}]

    np.random.seed(0)
    llm = ScriptedLLM(api_key="x", model="y", code_pattern=CPP_CODE_PATTERN)
    best = ModularEA(llm, budget=12, initial_solution=base)(problem)

    assert len(problem.seen) == 12 and np.isfinite(best.fitness)
    by_id = {s.id: s for s in problem.seen}
    for child in problem.seen[1:]:
        assert np.isfinite(child.fitness), child.feedback
        chosen = child.metadata["mutated_components"]
        parent = extract_functions(normalize_region(by_id[child.parent_ids[0]].code))
        merged = extract_functions(normalize_region(child.code))
        for name in problem.components:
            if name not in chosen:
                assert merged[name] == parent[name], name
        assert ("4096" in merged["rephase"]) == (
            "rephase" in chosen or "4096" in parent["rephase"]
        )


def test_load_instance_folder(tmp_path):
    import json

    from iohblade.benchmarks.sat.sat_utils import load_instance_folder

    for i in range(10):
        write_dimacs(tmp_path / f"i{i}.cnf", 3, [[1, 2, 3]])
    labels = {f"i{i}.cnf": "SAT" for i in range(5)}
    (tmp_path / "labels.json").write_text(json.dumps({"labels": labels}))

    train, test, expected = load_instance_folder(tmp_path, test_fraction=0.3)
    assert len(train) == 7 and len(test) == 3
    assert not set(train) & set(test)
    assert expected[str(tmp_path / "i0.cnf")] == "SAT"
    assert expected[str(tmp_path / "i9.cnf")] is None
    assert load_instance_folder(tmp_path, test_fraction=0.3)[1] == test
    assert load_instance_folder(tmp_path, test_fraction=0.3, seed=1)[1] != test


def test_heuristics_can_use_std_sort(problem):
    # Evaluation 8 of the queen6_6 demo failed to compile on std::sort
    # before the template included <algorithm>.
    code = replace_function(
        problem.baseline_heuristics,
        "rephase_condition",
        "    std::vector<int> v{3, 1, 2};\n"
        "    std::sort(v.begin(), v.end());\n"
        "    return v.at(0) == 1 && rephases >= rephase_limit;",
    )
    sol = problem.evaluate(Solution(code=code))
    assert np.isfinite(sol.fitness), sol.feedback


# --- registry and YAML support -------------------------------------------


def test_registered_as_builtin_problem():
    from iohblade.registry import BuiltinProblem, registry

    assert registry.resolve("problem", BuiltinProblem.AUTOSAT) is AutoSAT


def test_shipped_baseline_matches_template(problem):
    # easysat/baseline_heuristics.cpp is the smoke_test_solution for
    # `iohblade check`; it must stay identical to the template's region.
    from iohblade.benchmarks.sat.autosat import TEMPLATE_DIR

    shipped = (TEMPLATE_DIR.parent / "baseline_heuristics.cpp").read_text()
    assert shipped.strip() == problem.baseline_heuristics.strip()


def test_instances_folder_is_split_and_labelled(tmp_path):
    import json

    for i in range(5):
        write_dimacs(tmp_path / f"i{i}.cnf", 3, [[1, 2, 3]])
    labels = {"i0.cnf": "SAT", "i1.cnf": "SAT"}
    (tmp_path / "labels.json").write_text(json.dumps({"labels": labels}))

    problem = AutoSAT(instances=str(tmp_path), test_fraction=0.4, timeout=2)
    assert len(problem.training_instances) == 3
    assert len(problem.test_instances) == 2
    assert problem.expected[str(tmp_path / "i0.cnf")] == "SAT"
    d = problem.to_dict()
    assert d["instances"] == str(tmp_path) and d["split_seed"] == 0

    override = AutoSAT(
        instances=str(tmp_path), expected={str(tmp_path / "i0.cnf"): "UNSAT"}
    )
    assert override.expected[str(tmp_path / "i0.cnf")] == "UNSAT"


def test_instances_and_train_instances_are_exclusive(tmp_path):
    write_dimacs(tmp_path / "a.cnf", 3, [[1, 2, 3]])
    with pytest.raises(ValueError):
        AutoSAT()
    with pytest.raises(ValueError):
        AutoSAT(train_instances=[tmp_path / "a.cnf"], instances=str(tmp_path))
    with pytest.raises(ValueError):
        AutoSAT(instances=str(tmp_path), test_instances=[tmp_path / "a.cnf"])
