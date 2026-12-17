# BiMark

This directory contains a lightly vendored copy of the authors' reference
scripts for comparison while developing the reproduction. The reusable
benchmark does not call these scripts: the gym's method is the plugin
`method/bimark/plugin.py`, and generation and scoring run through `eval/`.

The archived scripts may still contain paper-scale defaults such as remote
model names or task datasets. Use the packaged scripts in `scripts/` for
offline compute-node jobs.
