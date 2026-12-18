#!/bin/bash
# Temporary (CPU) job: re-score the saved hardening runs with the final
# evaluator rules. The full GPU hardening job is restored after this job.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/hardened/rescore.sh
