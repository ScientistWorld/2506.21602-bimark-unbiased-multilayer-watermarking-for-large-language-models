#!/bin/bash
# TEMPORARY (redteam iteration): run the redteam audit. Restored with git afterwards.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
