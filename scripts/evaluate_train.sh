#!/bin/bash
# Evaluate the visible train slice of pre-generated BiMark artifacts.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
