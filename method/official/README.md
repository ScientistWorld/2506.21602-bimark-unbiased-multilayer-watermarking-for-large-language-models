# BiMark

This directory contains a lightly vendored copy of the authors' reference
scripts for comparison while developing the reproduction. The reusable
benchmark does not call these scripts: active generation runs through
`method/run_generation.py`, and active scoring runs through `eval/`.

The archived scripts may still contain paper-scale defaults such as remote
model names or task datasets. Use the packaged scripts in `scripts/` for
offline compute-node jobs.
