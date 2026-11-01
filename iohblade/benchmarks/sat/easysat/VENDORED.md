# Vendored: EasySAT

- Source: https://github.com/shaowei-cai-group/EasySAT
- Commit: 346eabd61a1692a8a4bead5b1f032be4b161b8ed (upstream date 2023-03-08)
- Vendored: 2026-10-20
- License: MIT, see `upstream/LICENSE`

`upstream/` is an unmodified copy of the files above and must not be edited.
Local changes (heuristic hooks for AutoSAT-style search, proof logging) go
in a separate `template/` directory so `diff -ru upstream template` shows
every change made to the solver.
