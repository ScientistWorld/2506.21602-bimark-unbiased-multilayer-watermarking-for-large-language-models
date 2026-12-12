#!/bin/bash
# TEMPORARY (redteam iteration): run the redteam audit. Restored with git afterwards.
set -uo pipefail
cd /home/user
RT_STEPS="shortcut_posthoc_keyed" bash redteam/run_all.sh
