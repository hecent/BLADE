# AutoSAT in BLADE: handover notes

Reproduction of AutoSAT (Sun et al., 2024, [arXiv:2402.10705](https://arxiv.org/abs/2402.10705))
in BLADE 1.2: an LLM rewrites the heuristics of the CDCL solver EasySAT
and the search keeps rewrites that make it faster. Everything here is on
the `autosat-v1.2` branch of [hecent/BLADE](https://github.com/hecent/BLADE).

## Where things are

| What | Where |
| --- | --- |
| Problem class (compile, run, verify, score) | `iohblade/benchmarks/sat/autosat.py`, registry key `autosat` |
| Helpers (splicing, validation, DIMACS, PAR-2, instance folders) | `iohblade/benchmarks/sat/sat_utils.py` |
| EasySAT: original and the version with nine editable heuristics | `iohblade/benchmarks/sat/easysat/upstream/`, `.../template/` |
| The paper's (1+1) EA | `iohblade/methods/modular_ea.py` (`ModularEA`) |
| LLaMEA starting from a given solution, custom role prompt | `iohblade/methods/llamea.py` (`initial_solutions`, `role_prompt`) |
| Build a labelled instance set | `examples/build-autosat-instances.py` |
| Compare methods over several seeds | `examples/compare-autosat-methods.py` |
| Re-time and summarise a comparison | `examples/analyse-autosat-comparison.py` |
| One-instance demo with a final speed-up table | `examples/demo-autosat-single.py` |
| Paper-style SCPC run (two methods) | `examples/run-autosat.py` |
| Docs | `docs/benchmarks.rst`, section "SAT Solving" |
| Tests | `tests/unit/test_autosat_problem.py`, `test_easysat_template.py`, `test_method.py` |

**Not in git** (git-ignored, copied separately):

- `cnf_tests/`: the paper's datasets (zips, re-downloadable from the link in
  the [authors' README](https://github.com/YiwenAI/AutoSAT)) and the instance
  sets built from them:
  - `cnf_tests/SCPC/` with `labels.json` (33 instances, labelled by CaDiCaL)
  - `cnf_tests/autosat-quick/` (17 instances, EasySAT 2–12 s; use `--split-seed 4`)
  - `cnf_tests/autosat-mixed/` (63 instances, EasySAT 2–60 s)
- `results/`: the runs behind the reports (`AutoSAT-SCPC`, `AutoSAT-demo-*`,
  `compare-autosat-quick-flashlite`, `compare-autosat-quick-flash38`).
  `AutoSAT-SCPC-buggy` and `broken-402-*` are failed runs kept for reference only.
- `tools/kissat-sc2023/`: the reference solver. Rebuild with
  `git clone --depth 1 --branch sc2023 https://github.com/arminbiere/kissat tools/kissat-sc2023 && cd tools/kissat-sc2023 && ./configure && make`.

## Running

On the lab machines, `uv` may not be on the `PATH` (it is installed per
machine in `/home/<user>`, which is not shared). The project environment
works without it:

```bash
cd ~/Documents/BLADE            # the autosat-v1.2 branch
.venv/bin/python examples/demo-autosat-single.py \
    --instance cnf_tests/autosat-quick/CNP__queen6_6.col_color6.cnf --budget 30 --timeout 60

.venv/bin/python examples/compare-autosat-methods.py \
    --instances cnf_tests/autosat-quick --split-seed 4 --timeout 30 --budget 30 \
    --methods autosat-ea llamea-1+1 llamea-1+1-small --runs 3 --n-jobs 4 --tag flashlite

.venv/bin/python examples/analyse-autosat-comparison.py results/compare-autosat-quick-flashlite
```

Long runs: prefix with `PYTHONUNBUFFERED=1 nohup` and redirect to a log.
The LLM is Gemini (`GEMINI_API_KEY`); `--model` picks the model. LLM
answers are C++, so the LLM needs `code_pattern=CPP_CODE_PATTERN`.

YAML experiments work too (`type: autosat`, `params: {instances: <folder>}`);
see `docs/benchmarks.rst`. Relative `instances` paths start at the folder
`iohblade` is run from, not the YAML file's folder.

## Pitfalls (learned the hard way)

1. **Timing noise from load.** Fitness is CPU time, which rises and varies
   once more solvers run than the machine has physical cores (hyper-threads
   share a core). Measured on `palain` (48 cores): up to 20 solvers at once,
   identical solvers agree within 1%; at 60–90 they differ by 10–15%, enough
   for elitist selection to keep noise as "improvements". Keep
   `n_jobs x training instances` at about a third of the physical cores
   (`lscpu`), e.g. `--n-jobs 4` with 10 training instances on `code-1`.
   Check `uptime` first: the machines are shared.
2. **Judge results only by quiet re-timing.** The analysis script re-times
   the baseline and each best solver three times, one at a time; in-search
   timings were up to 70% higher than quiet ones.
3. **API credits.** A refused LLM call (e.g. HTTP 402 when prepaid credit runs
   out) is scored by the methods as an empty candidate and still uses budget.
   `compare-autosat-methods.py` therefore stops after 5 failed calls in a row
   and prints the error. Cost guide: 9 runs x 30 evaluations cost about $1
   with Gemini Flash Lite; 6 runs with Flash 3.8 cost about $8–10.
4. **UNSAT answers are only checked against labels** (from Kissat or
   CaDiCaL), not against proofs. Use labelled instance sets.
5. **EasySAT is deterministic** (it never seeds `rand()`), so identical
   heuristics give identical searches; `test_easysat_template.py` relies on
   this to check the template against the original.

## State of the results

Summarised in the progress report given to the supervisor (3 December 2026):

- AutoSAT-EA improved EasySAT on SCPC (4/13 held-out instances solved
  against 0/13) and on `queen6_6` (1.70x and 1.56x, verified).
- LLaMEA never improved EasySAT. When the LLM picks what to change, it
  rewrites a few functions (clause reduction) and ignores others, including
  ones where AutoSAT-EA found gains.
- The 15-run comparison on `autosat-quick` was inconclusive because it ran
  about 150 solvers at once on `code-1` (pitfall 1). The Flash 3.8 runs of
  free-form LLaMEA stopped at 18 and 20 of 30 evaluations when credits ran out.
- LLaMEA-SAGE's feature guidance parses Python only and silently does
  nothing on C++ (a `try/except: pass` in LLaMEA); not yet reported upstream.

## Suggested next steps

1. Rerun the comparison at `--n-jobs 4` on medium instances (EasySAT 15–60 s;
   build a stratified subset of `autosat-mixed`).
2. Add a LLaMEA operator that names a randomly chosen function to rewrite,
   to test whether the LLM's choice of functions is what holds LLaMEA back.
3. Repeat SCPC with 3 seeds per method.
4. Before a pull request to BLADE: rebase onto the latest `main`, and decide
   whether the experiment scripts belong upstream or only the core
   (`AutoSAT`, `ModularEA`, the LLaMEA options).
