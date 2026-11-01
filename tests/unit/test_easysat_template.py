import random
import shutil
import subprocess
from pathlib import Path

import pytest

import iohblade

EASYSAT_DIR = Path(iohblade.__file__).parent / "benchmarks" / "sat" / "easysat"

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None, reason="g++ is required to build EasySAT"
)

# (n_vars, seed) pairs at the 3-SAT phase transition. The 150-variable
# instances trigger restarts and rephases; the 200-variable ones also cross
# EasySAT's reduce limit (seeds 0, 1, 5, 6, 7), covering SAT and UNSAT runs.
INSTANCES = [(150, s) for s in range(8)] + [(200, s) for s in (0, 1, 2, 3, 5, 6, 7)]


def random_3sat(n_vars, seed):
    # Only Random.random() has a sequence guaranteed across Python versions.
    rng = random.Random(seed)
    clauses = []
    for _ in range(round(4.26 * n_vars)):
        vs = set()
        while len(vs) < 3:
            vs.add(1 + int(rng.random() * n_vars))
        clauses.append([v if rng.random() < 0.5 else -v for v in sorted(vs)])
    return clauses


def write_dimacs(path, n_vars, clauses):
    lines = [f"p cnf {n_vars} {len(clauses)}"]
    lines += [" ".join(map(str, c)) + " 0" for c in clauses]
    path.write_text("\n".join(lines) + "\n")


def run_solver(binary, cnf):
    proc = subprocess.run(
        [str(binary), str(cnf)], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def model_satisfies(clauses, stdout):
    tokens = stdout.split()
    true_lits = {int(t) for t in tokens[tokens.index("v") + 1 :] if t != "0"}
    return all(any(lit in true_lits for lit in c) for c in clauses)


@pytest.fixture(scope="module")
def binaries(tmp_path_factory):
    out = tmp_path_factory.mktemp("easysat")
    built = {}
    for name in ("upstream", "template"):
        built[name] = out / name
        subprocess.run(
            [
                "g++",
                "-O3",
                str(EASYSAT_DIR / name / "EasySAT.cpp"),
                "-o",
                str(built[name]),
            ],
            check=True,
            capture_output=True,
        )
    return built


def test_template_has_one_heuristics_region():
    src = (EASYSAT_DIR / "template" / "EasySAT.cpp").read_text()
    assert src.count("// BEGIN HEURISTICS") == 1
    assert src.count("// END HEURISTICS") == 1
    assert src.index("// BEGIN HEURISTICS") < src.index("// END HEURISTICS")


@pytest.mark.parametrize("n_vars,seed", INSTANCES)
def test_template_matches_upstream(binaries, tmp_path, n_vars, seed):
    clauses = random_3sat(n_vars, seed)
    cnf = tmp_path / "instance.cnf"
    write_dimacs(cnf, n_vars, clauses)

    upstream = run_solver(binaries["upstream"], cnf)
    template = run_solver(binaries["template"], cnf)

    # EasySAT never seeds rand(), so identical heuristics give identical
    # search and byte-identical output, including the model.
    assert template == upstream
    if "s SATISFIABLE" in template:
        assert model_satisfies(clauses, template)
    else:
        assert "s UNSATISFIABLE" in template
