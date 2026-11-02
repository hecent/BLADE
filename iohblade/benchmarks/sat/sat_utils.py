"""Helpers for the AutoSAT benchmark: CNF handling, solver output parsing,
PAR-2 scoring, and splicing/validating LLM-written EasySAT heuristics.

Only the standard library is used so the module can be imported inside the
lightweight evaluation environment that BLADE creates for each problem.
"""

import json
import random
import re
from pathlib import Path

BEGIN_MARKER = "// BEGIN HEURISTICS"
END_MARKER = "// END HEURISTICS"

# The nine heuristic functions AutoSAT searches over (Sun et al., 2024).
HEURISTIC_FUNCTIONS = (
    "restart",
    "restart_condition",
    "restart_condition_update",
    "reduce",
    "reduce_condition",
    "rephase",
    "rephase_condition",
    "bump_var",
    "bump_var_heuristic",
)

# Identifiers heuristics must not use: process control, file I/O, and
# writing to stdout (which could forge the solver's "s ..." answer line).
FORBIDDEN_IDENTIFIERS = (
    "system",
    "popen",
    "fork",
    "vfork",
    "execl",
    "execlp",
    "execv",
    "execve",
    "execvp",
    "syscall",
    "kill",
    "dlopen",
    "mmap",
    "fopen",
    "freopen",
    "ofstream",
    "ifstream",
    "fstream",
    "unlink",
    "rename",
    "thread",
    "pthread_create",
    "asm",
    "__asm__",
    "printf",
    "puts",
    "putchar",
    "fwrite",
    "write",
    "cout",
)


class HeuristicsError(ValueError):
    """Raised when LLM-written heuristics are malformed or not allowed."""


def _mask_comments_and_strings(src):
    """Return ``src`` with comments and string/char literal contents blanked.

    Positions and newlines are preserved so indices into the masked text are
    valid indices into ``src``.
    """
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif src.startswith("/*", i):
            end = src.find("*/", i + 2)
            end = n if end == -1 else end + 2
            for k in range(i, end):
                if out[k] != "\n":
                    out[k] = " "
            i = end
        elif c in "\"'":
            i += 1
            while i < n and src[i] != c and src[i] != "\n":
                if src[i] == "\\":
                    out[i] = " "
                    i += 1
                if i < n:
                    out[i] = " "
                    i += 1
            i += 1
        else:
            i += 1
    return "".join(out)


def get_region(src):
    """Return the text strictly between the heuristics markers in ``src``."""
    begins, ends = src.count(BEGIN_MARKER), src.count(END_MARKER)
    if begins != 1 or ends != 1:
        raise HeuristicsError(
            f"Expected exactly one '{BEGIN_MARKER}' and one '{END_MARKER}' "
            f"marker, found {begins} and {ends}."
        )
    start = src.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = src.index(END_MARKER)
    if end < start:
        raise HeuristicsError(f"'{END_MARKER}' appears before '{BEGIN_MARKER}'.")
    return src[start:end]


def normalize_region(code):
    """Accept heuristics with or without the markers; return the inner text."""
    if BEGIN_MARKER in code or END_MARKER in code:
        return get_region(code)
    return code


def splice(template_src, region):
    """Replace the heuristics region of ``template_src`` with ``region``."""
    get_region(template_src)  # validates the template's markers
    start = template_src.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = template_src.index(END_MARKER)
    return template_src[:start] + "\n" + region.strip("\n") + "\n" + template_src[end:]


_HEADER_RE = re.compile(
    r"^(?:[A-Za-z_][\w\s\*&:<>,]*?\s)?Solver::(\w+)\s*\([^()]*\)\s*(?:const\s*)?$"
)


def extract_functions(region, require_all=True):
    """Split a heuristics region into its ``Solver::`` function definitions.

    Enforces the AutoSAT rules: only the nine heuristic functions, each
    defined once, and nothing else at top level (no helper functions, global
    variables, or preprocessor directives). Also rejects forbidden
    identifiers. With ``require_all`` every one of the nine must be present.
    Returns a dict mapping function name to its source text.
    """
    masked = _mask_comments_and_strings(region)

    for name in FORBIDDEN_IDENTIFIERS:
        if re.search(rf"(?<![\w:]){re.escape(name)}\b", masked) or re.search(
            rf"std::{re.escape(name)}\b", masked
        ):
            raise HeuristicsError(
                f"Use of '{name}' is not allowed in the heuristics "
                "(no process control, file I/O, or printing)."
            )

    functions = {}
    depth, chunk_start, header_start = 0, 0, 0
    for i, c in enumerate(masked):
        if depth == 0:
            if c == "#":
                raise HeuristicsError(
                    "Preprocessor directives (#include, #define, ...) are "
                    "not allowed in the heuristics."
                )
            if c == ";":
                snippet = region[chunk_start : i + 1].strip()
                raise HeuristicsError(
                    "Top-level declarations such as global variables are not "
                    f"allowed in the heuristics. Found: {snippet[:80]}"
                )
            if c == "}":
                raise HeuristicsError("Unbalanced braces in the heuristics.")
        if c == "{":
            if depth == 0:
                header = " ".join(masked[chunk_start:i].split())
                match = _HEADER_RE.match(header)
                if not match:
                    raise HeuristicsError(
                        "Only definitions of the Solver heuristic functions "
                        f"are allowed. Found: {header[:80]}"
                    )
                name = match.group(1)
                if name not in HEURISTIC_FUNCTIONS:
                    raise HeuristicsError(
                        f"Solver::{name} is not one of the heuristic functions "
                        f"({', '.join(HEURISTIC_FUNCTIONS)}); new functions "
                        "are not allowed."
                    )
                if name in functions:
                    raise HeuristicsError(f"Solver::{name} is defined twice.")
                header_start = chunk_start + (
                    len(masked[chunk_start:i]) - len(masked[chunk_start:i].lstrip())
                )
                functions[name] = None
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                functions[name] = region[header_start : i + 1]
                chunk_start = i + 1
    if depth != 0:
        raise HeuristicsError("Unbalanced braces in the heuristics.")
    trailing = masked[chunk_start:].strip()
    if trailing:
        raise HeuristicsError(
            f"Unexpected code after the last function: {trailing[:80]}"
        )

    missing = [f for f in HEURISTIC_FUNCTIONS if f not in functions]
    if require_all and missing:
        raise HeuristicsError(
            "All nine heuristic functions must be defined; missing: "
            + ", ".join(missing)
        )
    return functions


def merge_functions(parent_code, child_code, names):
    """Replace the functions ``names`` of the parent heuristics with those in
    the child, keeping every other parent function unchanged.

    The child may contain all nine functions or only the replaced ones.
    Returns the merged region including the markers.
    """
    parent = extract_functions(normalize_region(parent_code))
    child = extract_functions(normalize_region(child_code), require_all=False)
    missing = [n for n in names if n not in child]
    if missing:
        raise HeuristicsError(
            "The answer must contain the function(s) to rewrite; missing: "
            + ", ".join(missing)
        )
    merged = {f: child[f] if f in names else parent[f] for f in HEURISTIC_FUNCTIONS}
    body = "\n\n".join(merged[f] for f in HEURISTIC_FUNCTIONS)
    return f"{BEGIN_MARKER}\n{body}\n{END_MARKER}"


def parse_dimacs(path):
    """Read a DIMACS CNF file. Returns ``(n_vars, clauses)``."""
    n_vars, clauses, current = 0, [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] == "c":
                continue
            if line[0] == "p":
                n_vars = int(line.split()[2])
                continue
            if line[0] == "%":  # SATLIB files end with "%" and "0"
                break
            for tok in line.split():
                lit = int(tok)
                if lit == 0:
                    clauses.append(current)
                    current = []
                else:
                    current.append(lit)
    if current:
        clauses.append(current)
    return n_vars, clauses


def write_dimacs(path, n_vars, clauses):
    lines = [f"p cnf {n_vars} {len(clauses)}"]
    lines += [" ".join(map(str, c)) + " 0" for c in clauses]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def random_3sat(n_vars, seed, ratio=4.26):
    """Uniform random 3-SAT with ``round(ratio * n_vars)`` clauses.

    Only ``Random.random()`` is used because it is the one method whose
    sequence Python guarantees across versions.
    """
    rng = random.Random(seed)
    clauses = []
    for _ in range(round(ratio * n_vars)):
        vs = set()
        while len(vs) < 3:
            vs.add(1 + int(rng.random() * n_vars))
        clauses.append([v if rng.random() < 0.5 else -v for v in sorted(vs)])
    return clauses


def parse_solver_output(stdout):
    """Parse SAT-competition style output.

    Returns ``(status, model)`` where status is "SAT", "UNSAT" or None and
    model is the set of literals from the ``v`` lines (SAT only).
    """
    status, model = None, set()
    for line in stdout.splitlines():
        if line.startswith("s "):
            answer = line[2:].strip()
            if answer == "SATISFIABLE":
                status = "SAT"
            elif answer == "UNSATISFIABLE":
                status = "UNSAT"
        elif line.startswith("v "):
            model.update(int(t) for t in line[2:].split() if t != "0")
    return status, (model if status == "SAT" else None)


def check_model(clauses, model):
    """True if the set of literals ``model`` is consistent and satisfies all
    ``clauses``."""
    if any(-lit in model for lit in model):
        return False
    return all(any(lit in model for lit in clause) for clause in clauses)


def par2(cpu_times, timeout):
    """Penalised average runtime: unsolved runs (None) count as 2 * timeout."""
    penalised = [
        t if t is not None and t <= timeout else 2 * timeout for t in cpu_times
    ]
    return sum(penalised) / len(penalised)


def load_instance_folder(folder, test_fraction=0.4, seed=0):
    """Split the ``*.cnf`` files in ``folder`` into train and test sets.

    Statuses are read from ``folder/labels.json`` if present, a JSON object
    whose "labels" entry maps file names to "SAT", "UNSAT" or null. The split
    is a seeded shuffle of the sorted file names, so it is reproducible.

    Returns ``(train_paths, test_paths, expected)`` where ``expected`` maps
    each path (as a string) to its status, ready for ``AutoSAT``.
    """
    folder = Path(folder)
    paths = sorted(folder.glob("*.cnf"))
    if not paths:
        raise FileNotFoundError(f"No .cnf files in {folder}")
    labels_file = folder / "labels.json"
    labels = (
        json.loads(labels_file.read_text())["labels"] if labels_file.exists() else {}
    )
    random.Random(seed).shuffle(paths)
    n_test = round(test_fraction * len(paths))
    test, train = sorted(paths[:n_test]), sorted(paths[n_test:])
    expected = {str(p): labels.get(p.name) for p in paths}
    return train, test, expected
