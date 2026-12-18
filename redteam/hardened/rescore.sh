#!/bin/bash
# Re-score the saved hardening runs (tmp/hardening/raw_*) with the current
# evaluator code: no model, CPU only.  Used after the evaluator's scoring
# rules changed (constraint tolerance, failure reasons) so the stored scores
# come from the same reference runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
HD=tmp/hardening
python eval/test/evaluate.py --rescore "$HD/raw_official_test" --output scoring/scores_test.json || echo "!!! rescore official test failed"
python eval/train/evaluate.py --rescore "$HD/raw_official_train" --output scoring/scores_train.json || echo "!!! rescore official train failed"
cp scoring/scores_train.json scoring/scores.json
python eval/test/evaluate.py --rescore "$HD/raw_A" --output "$HD/scores_A.json" || echo "!!! rescore A failed"
python eval/test/evaluate.py --rescore "$HD/raw_B" --output "$HD/scores_B.json" || echo "!!! rescore B failed"
for i in 1 2; do
  python eval/test/evaluate.py --rescore "$HD/raw_noise_$i" --output "$HD/scores_noise_$i.json" || echo "!!! rescore noise $i failed"
done
python redteam/hardened/summarise.py || echo "!!! summary failed"
python validate.py --post-design || echo "!!! validate reported problems"
