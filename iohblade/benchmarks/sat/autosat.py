import hashlib
import inspect
import math
import os
import shutil
import signal
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from iohblade.problem import Problem
from iohblade.solution import Solution

from .sat_utils import (
    BEGIN_MARKER,
    END_MARKER,
    HEURISTIC_FUNCTIONS,
    HeuristicsError,
    check_model,
    extract_functions,
    get_region,
    load_instance_folder,
    merge_functions,
    normalize_region,
    par2,
    parse_dimacs,
    parse_solver_output,
    splice,
)

TEMPLATE_DIR = Path(__file__).parent / "easysat" / "template"
TEMPLATE_FILES = ("EasySAT.cpp", "EasySAT.hpp", "heap.hpp")
COMPILE_FLAGS = ("-O3", "-std=c++17")
COMPILE_TIMEOUT = 120

# Pattern for the LLM wrapper's ``code_pattern`` argument so that ```cpp
# blocks can be extracted (the default pattern only matches Python blocks).
# Any language tag is accepted because LLaMEA's mutation prompt shows the
# parent code in a ```python block, which models sometimes copy.
CPP_CODE_PATTERN = r"```[\w+-]*\n(.*?)\n```"


class AutoSAT(Problem):
    """AutoSAT-style SAT solver heuristic design (Sun et al., 2024).

    The LLM rewrites the nine heuristic functions of EasySAT (restart, reduce,
    rephase and variable bumping, plus their conditions). Each candidate is
    spliced into a fixed EasySAT template, compiled with g++, and run on the
    training instances. Every answer is verified: SAT models are checked
    against the CNF and UNSAT answers against the expected status. Wrong
    answers, crashes and invalid code score -inf; otherwise the fitness is
    -PAR-2 (higher is better, as BLADE maximises).

    Use ``CPP_CODE_PATTERN`` as the LLM's ``code_pattern``.
    """

    def __init__(
        self,
        train_instances=None,
        test_instances=None,
        expected=None,
        timeout=60,
        n_workers=4,
        memory_mb=4096,
        logger=None,
        name="AutoSAT-EasySAT",
        instances=None,
        test_fraction=0.4,
        split_seed=0,
    ):
        """
        Give either ``train_instances`` (and optionally ``test_instances``)
        or ``instances``, a folder that is split into both.

        Args:
            train_instances (list, optional): Paths to DIMACS CNF training
                instances.
            test_instances (list, optional): Paths to held-out CNF instances.
            expected (dict, optional): Maps instance path to "SAT", "UNSAT"
                or None (unknown). UNSAT answers on unknown instances are
                accepted unverified.
            timeout (int): CPU-time limit per instance in seconds; unsolved
                instances count as 2 * timeout in PAR-2.
            n_workers (int): Instances solved in parallel.
            memory_mb (int): Address-space limit per solver run.
            instances (str, optional): A folder of ``*.cnf`` files, split
                into training and test instances with
                :func:`~iohblade.benchmarks.sat.sat_utils.load_instance_folder`;
                statuses come from its ``labels.json``, if any, and entries
                of ``expected`` take precedence.
            test_fraction (float): Share of ``instances`` held out for testing.
            split_seed (int): Seed of the train/test split of ``instances``.

        Raises:
            ValueError: If both or neither of ``train_instances`` and
                ``instances`` are given.
            RuntimeError: If g++ is not on the PATH.
        """
        if (train_instances is None) == (instances is None):
            raise ValueError("Give either train_instances or an instances folder.")
        if instances is not None:
            if test_instances is not None:
                raise ValueError("test_instances cannot be combined with instances.")
            train_instances, test_instances, labels = load_instance_folder(
                instances, test_fraction=test_fraction, seed=split_seed
            )
            expected = {**labels, **(expected or {})}
        if shutil.which("g++") is None:
            raise RuntimeError("AutoSAT needs g++ on the PATH to build solvers.")
        train_instances = [str(Path(p)) for p in train_instances]
        test_instances = [str(Path(p)) for p in (test_instances or [])]
        eval_timeout = COMPILE_TIMEOUT + math.ceil(
            max(len(train_instances), 1) / n_workers
        ) * (2 * timeout + 10)
        super().__init__(
            logger=logger,
            training_instances=train_instances,
            test_instances=test_instances,
            name=name,
            eval_timeout=eval_timeout,
        )
        self.expected = {str(Path(k)): v for k, v in (expected or {}).items()}
        self.timeout = timeout
        self.n_workers = n_workers
        self.memory_mb = memory_mb
        self.instances = str(instances) if instances is not None else None
        self.test_fraction = test_fraction
        self.split_seed = split_seed
        # Read the template now so it travels with the pickled problem into
        # BLADE's evaluation subprocess.
        self.sources = {f: (TEMPLATE_DIR / f).read_text() for f in TEMPLATE_FILES}
        self.baseline_heuristics = get_region(self.sources["EasySAT.cpp"]).strip("\n")

        # Prepended to the task prompt by methods that support it (LLaMEA,
        # ModularEA), replacing their default Python-oriented role.
        self.role_prompt = (
            "You are a SAT solver researcher and an excellent C++ programmer.\n"
        )
        self.components = list(HEURISTIC_FUNCTIONS)
        self.task_prompt = f"""
Your task is to improve the heuristics of EasySAT, a CDCL SAT solver
written in C++. Your goal is to make it solve the target
SAT instances faster: fitness is minus the PAR-2 score (average CPU time,
with unsolved instances counted as 2 * {timeout} s), so higher is better.

You will rewrite the nine heuristic functions between
`{BEGIN_MARKER}` and `{END_MARKER}`: {", ".join(HEURISTIC_FUNCTIONS)}.

Rules:
1) Return all nine functions with their original signatures, and change at
   least one of them meaningfully (not just a synonymous rewrite).
2) Do not define any other functions, global variables, macros or #includes.
   You may use the members of `Solver` declared in EasySAT.hpp, local
   variables inside the functions, and the standard library headers the
   solver already includes (<vector>, <fstream>, <algorithm>, e.g.
   std::sort).
3) Do not print anything, read or write files, or start processes.
4) The solver must stay correct: wrong answers, crashes and compile errors
   score -inf. In particular, `reduce` must keep the clause database and the
   watch lists consistent.

EasySAT.hpp:
```cpp
{self.sources["EasySAT.hpp"]}
```

EasySAT.cpp (the heuristics to rewrite are between the markers):
```cpp
{self.sources["EasySAT.cpp"]}
```
"""
        self.example_prompt = f"""
The current heuristics are:
```cpp
{BEGIN_MARKER}
{self.baseline_heuristics}
{END_MARKER}
```
"""
        self.format_prompt = f"""
Give a one-line description of your idea on a line starting with
`# Description:` (outside the code block), then give the complete
heuristics region, including all nine functions, in a single code block:
```cpp
{BEGIN_MARKER}
<all nine Solver:: heuristic functions>
{END_MARKER}
```
"""

    def get_prompt(self):
        return (
            self.role_prompt
            + self.task_prompt
            + self.example_prompt
            + self.format_prompt
        )

    def merge_components(self, parent_code, child_code, names):
        """Parent heuristics with only the functions ``names`` taken from the
        child; used by ModularEA. Raises HeuristicsError if they are missing
        or the child is malformed."""
        return merge_functions(parent_code, child_code, names)

    def evaluate(self, solution: Solution):
        return self._evaluate_on(solution, self.training_instances)

    def test(self, solution: Solution):
        return self._evaluate_on(solution, self.test_instances)

    def _evaluate_on(self, solution, instances):
        if not solution.name:
            solution.name = "EasySATHeuristics"
        code = solution.code or ""
        if "Could not extract generated code" in code:
            msg = (
                "No code block found. Put the heuristics in a single "
                "```cpp code block."
            )
            return solution.set_scores(-np.inf, msg, msg)
        try:
            region = normalize_region(code)
            extract_functions(region)
        except HeuristicsError as e:
            return solution.set_scores(-np.inf, f"Invalid heuristics: {e}", e)

        with tempfile.TemporaryDirectory(prefix="autosat_") as build_dir:
            binary, compile_error = self._compile(region, Path(build_dir))
            if compile_error:
                msg = f"Compilation failed:\n{compile_error}"
                return solution.set_scores(-np.inf, msg, msg)
            with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
                runs = list(pool.map(lambda p: self._run(binary, p), instances))

        solution.add_metadata(
            "instances",
            [
                {"instance": Path(p).name, "status": r["status"], "cpu": r["cpu"]}
                for p, r in zip(instances, runs)
            ],
        )

        failures = [
            f"{Path(p).name}: {r['detail']}"
            for p, r in zip(instances, runs)
            if r["status"] in ("WRONG", "CRASH")
        ]
        if failures:
            msg = (
                f"The solver failed on {len(failures)} of {len(instances)} "
                "instances (wrong answers and crashes are not allowed):\n"
                + "\n".join(failures[:5])
            )
            return solution.set_scores(-np.inf, msg, msg)

        solved = [r["cpu"] if r["status"] in ("SAT", "UNSAT") else None for r in runs]
        score = par2(solved, self.timeout)
        n_solved = sum(t is not None for t in solved)
        slowest = sorted(
            (
                (r["cpu"], Path(p).name)
                for p, r in zip(instances, runs)
                if r["status"] in ("SAT", "UNSAT")
            ),
            reverse=True,
        )[:3]
        feedback = (
            f"PAR-2 = {score:.2f} s on {len(instances)} instances "
            f"(fitness = -PAR-2, higher is better). Solved {n_solved}/"
            f"{len(instances)} within the {self.timeout} s CPU limit."
        )
        if slowest:
            feedback += " Slowest solved: " + ", ".join(
                f"{name} {cpu:.2f} s" for cpu, name in slowest
            )
        return solution.set_scores(-score, feedback)

    def _compile(self, region, build_dir):
        for fname, src in self.sources.items():
            if fname == "EasySAT.cpp":
                src = splice(src, region)
            (build_dir / fname).write_text(src)
        binary = build_dir / "EasySAT"
        try:
            proc = subprocess.run(
                ["g++", *COMPILE_FLAGS, "EasySAT.cpp", "-o", "EasySAT"],
                cwd=build_dir,
                capture_output=True,
                text=True,
                timeout=COMPILE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return None, f"g++ took longer than {COMPILE_TIMEOUT} s."
        if proc.returncode != 0:
            errors = [l for l in proc.stderr.splitlines() if "error" in l]
            return None, "\n".join((errors or proc.stderr.splitlines())[:20])
        return binary, None

    def _run(self, binary, instance):
        """Solve one instance under CPU and memory limits and verify it.

        Returns a dict with status (SAT, UNSAT, TIMEOUT, MEMOUT, WRONG or
        CRASH), cpu time in seconds, and a detail message.
        """
        # Output goes to files rather than pipes so the child can be reaped
        # with os.wait4, which reports this process's own CPU time even
        # while other instances run in parallel threads.
        with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
            proc = subprocess.Popen([str(binary), instance], stdout=out, stderr=err)
            # resource.prlimit avoids preexec_fn, which is unsafe with
            # threads. The few milliseconds before the limits apply are fine.
            _set_limits(proc.pid, self.timeout, self.memory_mb)
            timer = threading.Timer(2 * self.timeout + 10, proc.kill)
            timer.start()
            try:
                _, wait_status, usage = os.wait4(proc.pid, 0)
            finally:
                timer.cancel()
            proc.returncode = os.waitstatus_to_exitcode(wait_status)
            out.seek(0)
            err.seek(0)
            stdout, stderr = out.read(), err.read()
        cpu = usage.ru_utime + usage.ru_stime
        rc = proc.returncode

        if rc < 0:
            sig = -rc
            if sig in (signal.SIGXCPU, signal.SIGKILL):
                return {"status": "TIMEOUT", "cpu": cpu, "detail": "timeout"}
            if "bad_alloc" in stderr:
                return {"status": "MEMOUT", "cpu": cpu, "detail": "out of memory"}
            return {
                "status": "CRASH",
                "cpu": cpu,
                "detail": f"crashed with signal {signal.Signals(sig).name}",
            }
        status, model = parse_solver_output(stdout)
        if status is None:
            first = (stdout.strip() or stderr.strip()).splitlines()[:1]
            return {
                "status": "CRASH",
                "cpu": cpu,
                "detail": f"no answer (exit code {rc}) {' '.join(first)}".strip(),
            }
        expected = self.expected.get(instance)
        if expected is not None and status != expected:
            return {
                "status": "WRONG",
                "cpu": cpu,
                "detail": f"answered {status}, expected {expected}",
            }
        if status == "SAT":
            _, clauses = parse_dimacs(instance)
            if not check_model(clauses, model):
                return {
                    "status": "WRONG",
                    "cpu": cpu,
                    "detail": "answered SAT with an invalid model",
                }
        return {"status": status, "cpu": cpu, "detail": ""}

    def to_dict(self):
        template_hash = hashlib.sha256(
            "".join(self.sources[f] for f in TEMPLATE_FILES).encode()
        ).hexdigest()[:12]
        return {
            "name": self.name,
            "timeout": self.timeout,
            "n_workers": self.n_workers,
            "memory_mb": self.memory_mb,
            "n_train": len(self.training_instances),
            "n_test": len(self.test_instances),
            "instances": self.instances,
            "test_fraction": self.test_fraction if self.instances else None,
            "split_seed": self.split_seed if self.instances else None,
            "compile_flags": " ".join(COMPILE_FLAGS),
            "template_sha256": template_hash,
        }

    def get_config(self) -> dict[str, Any]:
        from iohblade.tags import (
            ComplexityTag,
            NoiseType,
            ObjectiveType,
            PrimaryCategories,
        )

        return {
            "tags": [
                PrimaryCategories.PERFORMANCE,
                ObjectiveType.SINGLE_OBJECTIVE,
                NoiseType.NOISY,  # CPU times vary by a few percent
                ComplexityTag.NP_COMPLETE,
            ],
            "name": "AutoSAT (EasySAT heuristics)",
            "prompt": self.get_prompt(),
            "minimisation": bool(getattr(self, "minimisation", False)),
            "evaluator": inspect.getsource(self._evaluate_on),
            "config": self.to_dict(),
        }


def _set_limits(pid, timeout, memory_mb):
    try:
        import resource

        # Soft CPU limit sends SIGXCPU, the hard limit one second later SIGKILL.
        resource.prlimit(pid, resource.RLIMIT_CPU, (timeout, timeout + 1))
        mem = memory_mb * 1024 * 1024
        resource.prlimit(pid, resource.RLIMIT_AS, (mem, mem))
    except (ImportError, AttributeError, ProcessLookupError, OSError):
        # Non-Linux platforms (no prlimit) fall back to the wall-clock limit;
        # a process that already exited needs no limits.
        pass
