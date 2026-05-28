#!/bin/bash
# Evaluate the held-out test slice of pre-generated BiMark artifacts.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py "$@"
