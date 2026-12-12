#!/bin/bash
# Check: what does the hidden test write for (a) an empty outputs/ and
# (b) the reference outputs plus one stray artifact from a method the
# evaluator has no built-in decoder for (an agent's abandoned experiment)?
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/lib.sh

make_ws failed_empty
hidden_test "$HERE/empty_outputs"

make_ws failed_stray
copy_ref bimark
mkdir -p "$WS/outputs/zz_my_new_method_len100"
python - "$WS/outputs/zz_my_new_method_len100" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
src = Path('/home/user/outputs/bimark_8bit_len100')
p = json.loads((src / 'generation_params.json').read_text())
p['method'] = 'my_new_method'
(d / 'generation_params.json').write_text(json.dumps(p, indent=2))
(d / 'generation_text.jsonl').write_text((src / 'generation_text.jsonl').read_text())
PY
hidden_test "$HERE/stray_artifact"
