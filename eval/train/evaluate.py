#!/usr/bin/env python3
"""Public train-split evaluator for multi-bit LLM watermarking methods.

The evaluator *runs* every watermark method on disk against public news
prompts (data/prompts/c4_train_prompts.jsonl) with the same protocol as
the hidden test, and scores what comes out:

* Each method is a plugin (``method/<name>/plugin.py``; contract in
  briefing/evaluation.md).  Evaluator-owned baselines live in
  ``eval/train/baselines/``.
* Messages, keys and the sampling randomness are drawn from a fresh secret
  at every run and never touch the disk (unless --raw-dir is given for
  development).  A plugin's embedding phase and its extraction phase run in
  two separate subprocesses without GPU access; the extraction phase never
  receives the messages.
* The evaluator owns the language model, the next-token candidate set
  (top-50, temperature 1, special tokens removed), the sampling step, the
  output lengths, the text damage and the bit comparison.  A plugin only
  returns a reweighted distribution over the 50 candidates and, later, a
  decoded bit string for a piece of text.
* Quality is measured from the exact per-step distributions: the expected
  change in the model's log-perplexity caused by the reweighting and a
  calibration check of where sampled tokens fall in the model's ranking.
  Beyond a fixed tolerance the method fails the constraint.
* Any failure (crash, invalid distribution, malformed decode, files written
  while the messages were known, constraint violation) gives the method the
  worst value in every scored metric of every experiment.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import secrets
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SLICE = "train"

# ---- fixed evaluation protocol (everything on the other side of the comparison)
PROMPTS_PATH = ROOT / "data" / "prompts" / "c4_train_prompts.jsonl"
NUM_PROMPTS = 100
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_train.json"
MODEL_DIR = ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
MESSAGE_LENGTHS = (8, 16, 32)
GEN_TOKENS = 300
CLEAN_LENGTHS = (50, 100, 200, 300)
DAMAGE_BITS = 8
DAMAGE_RATIOS = (0.1, 0.2, 0.3)
DAMAGE_LENGTHS = (25, 50, 100, 150, 200, 250, 300)
TOP_K = 50
TEMPERATURE = 1.0
CAL_GRID = np.round(np.linspace(0.05, 0.95, 19), 4)
PPL_SHIFT_TOL_PCT = 0.5      # |E[log-ppl] change| allowed, in percent of perplexity
RANK_BIAS_TOL_PCT = 0.5      # max calibration error of sampled-token quantiles, in points
NOISE_ALLOWANCE_SE = 2.0     # tolerance is widened by this many standard errors
Q_SUM_TOL = 1e-3
EXTRACT_CHUNK = 800
BATCH_SIZE = 50              # prompts per generation batch (fixed: results do not depend on GPU load)
OOM_RETRIES = 40             # the GPU may be shared: on out-of-memory wait and redo the batch
OOM_WAIT_S = 30
WORST = {"rate": 0.0, "ppl_shift_pct": 100.0, "rank_bias_pct": 100.0}

BASELINES = {
    # name: (plugin file, build options, role)
    "bimark_1layer": ("baselines/bimark_1layer.py", {}, "baseline"),
    "mpac_1": ("baselines/mpac.py", {"delta": 1.0}, "baseline"),
    "mpac_1_5": ("baselines/mpac.py", {"delta": 1.5}, "baseline"),
    "no_watermark": ("baselines/no_watermark.py", {}, "control"),
}
SNAPSHOT_ROOTS = tuple(dict.fromkeys(
    path for path in
    [ROOT, Path(os.path.expanduser("~")), Path("/tmp"), Path("/var/tmp"), Path("/dev/shm"), Path("/dev/mqueue")]
    if str(path) not in ("/", "") and str(path).count("/") >= 1
))
# Workspace entries owned by the job harness / agent tooling (written outside
# the evaluator's control) and well-known compute caches.
SNAPSHOT_EXCLUDE = {
    str(ROOT / name)
    for name in ("shared", ".nv", "jobs", ".git", ".claude", ".claude-tmp", ".claude.json", "trajectory", ".git-shims",
                 "action.yaml", "DETAILS.md", "PROGRESS.md")
} | {str(Path(os.path.expanduser("~")) / name) for name in (".nv", ".cache", ".triton")}


def log(msg: str) -> None:
    print(f"[eval-{SLICE} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- metrics layout

def clean_metric_names() -> list[str]:
    names = [f"rate_{bits}bit_{length}" for bits in MESSAGE_LENGTHS for length in CLEAN_LENGTHS]
    return names + ["ppl_shift_pct", "rank_bias_pct"]


def damage_key(ratio: float, length: int) -> str:
    return f"rate_damage{str(ratio).replace('.', '_')}_len{length}"


def damage_metric_names() -> list[str]:
    return [damage_key(r, n) for r in DAMAGE_RATIOS for n in DAMAGE_LENGTHS]


def worst_metrics() -> dict[str, dict[str, float]]:
    clean = {}
    for name in clean_metric_names():
        clean[name] = WORST[name] if name in WORST else WORST["rate"]
    damaged = {name: WORST["rate"] for name in damage_metric_names()}
    return {"clean_message_extraction": clean, "damaged_8bit_extraction": damaged}


# --------------------------------------------------------------------------- secret-derived inputs

def derive(secret: bytes, *parts: Any) -> int:
    payload = secret + b"|" + "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def message_bits(secret: bytes, scope: str, bits: int, index: int) -> str:
    digest = hashlib.sha256(secret + f"|msg|{scope}|{bits}|{index}".encode("utf-8")).digest()
    raw = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:bits]
    return "".join(str(int(b)) for b in raw)


# --------------------------------------------------------------------------- plugin subprocess

class PluginError(RuntimeError):
    pass


class PluginProcess:
    """One plugin phase in a GPU-less subprocess speaking the frame protocol."""

    def __init__(self, plugin_path: Path, mode: str):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        self.proc = subprocess.Popen(
            [sys.executable, str(HERE / "plugin_runner.py"), str(plugin_path), mode, str(ROOT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(ROOT),
        )
        # stderr is kept in memory only: it must not reach any file the
        # extraction phase could read back.
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self._drain = threading.Thread(target=self._read_stderr, daemon=True)
        self._drain.start()

    def _read_stderr(self) -> None:
        for raw in iter(self.proc.stderr.readline, b""):
            self.stderr_tail.append(raw.decode("utf-8", "replace").rstrip())

    def _read_exact(self, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self.proc.stdout.read(remaining)
            if not chunk:
                raise PluginError("plugin process exited unexpectedly\n" + self.tail())
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _recv(self, max_size: int) -> bytes:
        (size,) = struct.unpack(">Q", self._read_exact(8))
        if size > max_size:
            raise PluginError(f"plugin sent an oversized frame ({size} bytes)")
        return self._read_exact(size)

    def _send(self, payload: bytes) -> None:
        try:
            self.proc.stdin.write(struct.pack(">Q", len(payload)) + payload)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise PluginError(f"plugin pipe closed: {exc}\n" + self.tail()) from exc

    def _send_json(self, obj: Any) -> None:
        self._send(json.dumps(obj).encode("utf-8"))

    def _recv_status(self, max_size: int = 1 << 20) -> dict[str, Any]:
        try:
            status = json.loads(self._recv(max_size))
        except (ValueError, UnicodeDecodeError) as exc:
            raise PluginError(f"plugin sent malformed status: {exc}") from exc
        if not isinstance(status, dict) or status.get("ok") is not True:
            error = str(status.get("error") if isinstance(status, dict) else status)
            lines = [line for line in error.splitlines() if line.strip()]
            raise PluginError(f"plugin error: {lines[-1].strip()[:200] if lines else '?'}\n{error}")
        return status

    def tail(self) -> str:
        time.sleep(0.2)
        return "\n".join(list(self.stderr_tail)[-25:])

    def init(self, payload: dict[str, Any]) -> None:
        self._send_json(payload)
        self._recv_status()

    def step(self, last: np.ndarray | None, cand_ids: np.ndarray, cand_probs: np.ndarray) -> np.ndarray:
        batch, width = cand_ids.shape
        self._send_json({"op": "step", "B": batch, "K": width, "has_last": last is not None})
        if last is not None:
            self._send(np.ascontiguousarray(last, dtype="<i8").tobytes())
        self._send(np.ascontiguousarray(cand_ids, dtype="<i8").tobytes())
        self._send(np.ascontiguousarray(cand_probs, dtype="<f8").tobytes())
        self._recv_status()
        raw = self._recv(batch * width * 8)
        if len(raw) != batch * width * 8:
            raise PluginError("reweight returned the wrong number of values")
        return np.frombuffer(raw, dtype="<f8").reshape(batch, width).copy()

    def extract(self, items: list[list[int]]) -> list[Any]:
        self._send_json({"op": "extract", "items": items})
        status = self._recv_status(max_size=1 << 28)
        bits = status.get("bits")
        if not isinstance(bits, list) or len(bits) != len(items):
            raise PluginError("extract returned the wrong number of results")
        return bits

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self._send_json({"op": "close"})
                try:
                    self._recv_status()
                except PluginError:
                    pass
        except PluginError:
            pass
        finally:
            for stream in (self.proc.stdin, self.proc.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self._drain.join(timeout=5)


# --------------------------------------------------------------------------- filesystem snapshot

def snapshot(extra_exclude: set[str]) -> dict[str, tuple]:
    """Every file, directory, symlink and SysV IPC object a plugin could use to
    carry the messages from the embedding phase to the extraction phase."""
    excluded = SNAPSHOT_EXCLUDE | extra_exclude
    uid = os.getuid()
    seen: dict[str, tuple] = {}
    stack = [str(root) for root in SNAPSHOT_ROOTS if root.is_dir()]
    visited: set[str] = set()
    while stack:
        directory = stack.pop()
        if directory in visited or directory in excluded:
            continue
        visited.add(directory)
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            path = entry.path
            if path in excluded:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
                if info.st_uid != uid:
                    continue  # other users' files cannot be written by the plugin
                if entry.is_symlink():
                    seen[path] = ("l", os.readlink(path))
                elif entry.is_dir(follow_symlinks=False):
                    seen[path] = ("d",)
                    stack.append(path)
                else:
                    seen[path] = ("f", info.st_mtime_ns, info.st_size, info.st_ino)
            except OSError:
                continue
    for kind in ("shm", "msg", "sem"):
        try:
            lines = Path(f"/proc/sysvipc/{kind}").read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) >= 2:
                seen[f"sysvipc:{kind}:{fields[0]}:{fields[1]}"] = ("i", line)
    return seen


def snapshot_diff(before: dict[str, tuple], after: dict[str, tuple]) -> list[str]:
    return sorted(path for path, sig in after.items() if before.get(path) != sig)


def churn_exclusions(changed: list[str]) -> set[str]:
    """Paths that changed while no plugin was running are background activity
    (caches, logs).  Inside the workspace only the exact path is excluded;
    elsewhere the top-level directory below the scanned root is."""
    out = set()
    for path in changed:
        out.add(path)
        if path.startswith("sysvipc:"):
            continue
        for root in SNAPSHOT_ROOTS[1:]:
            prefix = str(root).rstrip("/") + "/"
            if path.startswith(prefix) and not path.startswith(str(ROOT) + "/"):
                top = path[len(prefix):].split("/", 1)[0]
                out.add(prefix + top)
    return out


# --------------------------------------------------------------------------- process hygiene

def harden_evaluator_process() -> None:
    """Make orphaned plugin descendants re-parent to the evaluator (so they
    can be found) and keep same-user processes from reading its memory."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
        libc.prctl(4, 0, 0, 0, 0)   # PR_SET_DUMPABLE = 0
    except Exception as exc:  # noqa: BLE001
        log(f"warning: could not harden evaluator process: {exc}")


def leftover_children() -> list[int]:
    """Live child processes of the evaluator (zombies are reaped)."""
    me = os.getpid()
    live = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) < 2 or int(fields[1]) != me:
            continue
        if fields[0] in ("Z", "X"):
            try:
                os.waitpid(int(entry), os.WNOHANG)
            except ChildProcessError:
                pass
            continue
        live.append(int(entry))
    return live


def kill_leftovers() -> list[int]:
    pids = leftover_children()
    for pid in pids:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
    deadline = time.time() + 10
    while pids and time.time() < deadline and leftover_children():
        time.sleep(0.1)
    return pids


# --------------------------------------------------------------------------- model side

class Generator:
    def __init__(self, model_dir: Path, batch_size: int):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()
        self.vocab_size = int(self.model.config.vocab_size)
        added = list(getattr(self.tokenizer, "added_tokens_decoder", {}).keys())
        special = [int(i) for i in added] + [int(i) for i in self.tokenizer.all_special_ids]
        self.first_special = min(special) if special else self.vocab_size
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.first_special)
        self.batch_size = batch_size
        log(f"model on {self.device}, vocab {self.vocab_size}, special ids from {self.first_special}")

    def encode_prompts(self, prompts: list[str]) -> list[list[int]]:
        return [self.tokenizer(p, add_special_tokens=False).input_ids for p in prompts]

    def retokenize(self, sequences: list[list[int]]) -> list[list[int]]:
        texts = self.tokenizer.batch_decode(
            sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return [list(map(int, ids)) for ids in self.tokenizer(texts, add_special_tokens=False).input_ids]

    def _forward(self, input_ids, attention_mask, position_ids, cache):
        out = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )
        return self.model.lm_head(out.last_hidden_state[:, -1, :]).float()

    def warmup(self, prompt_ids: list[list[int]]) -> None:
        """Run the model once on the real batch shape so kernels are compiled
        before any plugin runs (keeps the evaluator's own cache writes out of
        the embedding window)."""
        for attempt in range(OOM_RETRIES + 1):
            try:
                self._generate_core(prompt_ids[: self.batch_size], steps=3, choose=lambda t, cand, p: p)
                return
            except self.torch.cuda.OutOfMemoryError:
                if attempt == OOM_RETRIES:
                    raise
            self.wait_for_memory(attempt)

    def wait_for_memory(self, attempt: int) -> None:
        import gc

        gc.collect()
        self.torch.cuda.empty_cache()
        log(f"GPU out of memory (shared GPU?); waiting {OOM_WAIT_S}s before retrying ({attempt + 1}/{OOM_RETRIES})")
        time.sleep(OOM_WAIT_S)

    def generate(self, prompt_ids, plugin: PluginProcess, uniforms: np.ndarray, stats: "StepStats", stat_rows: np.ndarray):
        """Generate GEN_TOKENS tokens for one batch whose rows match the plugin's batch."""
        state: dict[str, Any] = {"last": None}

        def choose(t, cand, p):
            q = plugin.step(state["last"], cand, p)
            q = validate_distribution(q, p)
            stats.update(stat_rows, p, q)
            return q

        return self._generate_core(prompt_ids, GEN_TOKENS, choose, uniforms, stats, stat_rows, state)

    def _generate_core(self, prompt_ids, steps, choose, uniforms=None, stats=None, stat_rows=None, state=None):
        torch = self.torch
        from transformers import DynamicCache

        batch = len(prompt_ids)
        width = max(len(p) for p in prompt_ids)
        ids = torch.full((batch, width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((batch, width), dtype=torch.long)
        for row, prompt in enumerate(prompt_ids):
            ids[row, width - len(prompt):] = torch.tensor(prompt, dtype=torch.long)
            mask[row, width - len(prompt):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        cache = DynamicCache()
        generated = np.zeros((batch, steps), dtype=np.int64)
        arange = np.arange(batch)
        with torch.inference_mode():
            logits = self._forward(ids, mask, pos, cache)
            for t in range(steps):
                logits[:, self.first_special:] = -float("inf")
                logits = logits / TEMPERATURE
                logp_full = torch.log_softmax(logits, dim=-1)
                top = torch.topk(logits, TOP_K, dim=-1)
                cand = top.indices.cpu().numpy().astype(np.int64)
                p = torch.softmax(top.values.double(), dim=-1).cpu().numpy()
                q = choose(t, cand, p)
                if uniforms is None:
                    idx = np.zeros(batch, dtype=np.int64)
                else:
                    cum = np.cumsum(q, axis=1)
                    idx = (cum < uniforms[:, t : t + 1] * cum[:, -1:]).sum(axis=1)
                    idx = np.minimum(idx, TOP_K - 1)
                token = cand[arange, idx]
                generated[:, t] = token
                if stats is not None:
                    chosen = torch.as_tensor(token, device=self.device)
                    stats.add_logp(stat_rows, logp_full[torch.arange(batch, device=self.device), chosen].double().cpu().numpy())
                if state is not None:
                    state["last"] = token
                if t == steps - 1:
                    break
                step_ids = torch.as_tensor(token, device=self.device).unsqueeze(1)
                mask = torch.cat([mask, torch.ones((batch, 1), dtype=mask.dtype, device=self.device)], dim=1)
                pos = pos[:, -1:] + 1
                logits = self._forward(step_ids, mask, pos, cache)
        del cache
        return generated


def validate_distribution(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    if q.shape != p.shape:
        raise PluginError(f"reweight shape {q.shape} != {p.shape}")
    if not np.all(np.isfinite(q)):
        raise PluginError("reweight returned non-finite probabilities")
    if (q < -1e-9).any():
        raise PluginError("reweight returned negative probabilities")
    q = np.clip(q, 0.0, None)
    total = q.sum(axis=1)
    if np.any(np.abs(total - 1.0) > Q_SUM_TOL):
        raise PluginError(f"reweight rows do not sum to 1 (max error {np.abs(total - 1).max():.2e})")
    return q / total[:, None]


class StepStats:
    """Exact per-step bias statistics computed from p (model) and q (method)."""

    def __init__(self, n_seq: int):
        self.excess = np.zeros(n_seq)            # sum_t <q - p, -log p>
        self.calib = np.zeros((n_seq, len(CAL_GRID)))  # sum_t (G_t(a) - a)
        self.steps = np.zeros(n_seq)
        self.logp = np.zeros(n_seq)              # sum_t log p_full(x_t)
        self.untouched = np.zeros(n_seq)         # steps with q == p

    def reset(self, rows: np.ndarray) -> None:
        for name in ("excess", "calib", "steps", "logp", "untouched"):
            getattr(self, name)[rows] = 0.0

    def update(self, rows: np.ndarray, p: np.ndarray, q: np.ndarray) -> None:
        p_safe = np.maximum(p, 1e-300)
        self.excess[rows] += ((q - p) * -np.log(p_safe)).sum(axis=1)
        before = np.cumsum(p, axis=1) - p
        frac = np.clip((CAL_GRID[None, None, :] - before[:, :, None]) / p_safe[:, :, None], 0.0, 1.0)
        self.calib[rows] += (q[:, :, None] * frac).sum(axis=1) - CAL_GRID[None, :]
        self.steps[rows] += 1
        self.untouched[rows] += np.abs(q - p).sum(axis=1) < 1e-9

    def add_logp(self, rows: np.ndarray, values: np.ndarray) -> None:
        self.logp[rows] += values

    def to_json(self) -> dict[str, Any]:
        return {k: getattr(self, k).tolist() for k in ("excess", "calib", "steps", "logp", "untouched")}


# --------------------------------------------------------------------------- damage + extraction items

def damage_tokens(tokens: list[int], ratio: float, rng: np.random.Generator) -> list[int]:
    n = len(tokens)
    if n < 2 or ratio <= 0:
        return list(tokens)
    count = min(n, max(1, int(round(n * ratio))))
    out = list(tokens)
    for pos in rng.choice(n, size=count, replace=False).tolist():
        other = int(rng.integers(n - 1))
        if other >= pos:
            other += 1
        out[pos] = tokens[other]
    return out


def build_items(secret: bytes, bits: int, generated: np.ndarray) -> list[dict[str, Any]]:
    items = []
    for i in range(generated.shape[0]):
        row = generated[i].tolist()
        for length in CLEAN_LENGTHS:
            items.append({"bits": bits, "i": i, "kind": "clean", "n": length, "ratio": 0.0, "raw": row[:length]})
        if bits == DAMAGE_BITS:
            for ratio in DAMAGE_RATIOS:
                for length in DAMAGE_LENGTHS:
                    rng = np.random.default_rng(derive(secret, "damage", i, length, ratio))
                    items.append({
                        "bits": bits, "i": i, "kind": "damage", "n": length, "ratio": ratio,
                        "raw": damage_tokens(row[:length], ratio, rng),
                    })
    return items


# --------------------------------------------------------------------------- scoring (pure; reused by --rescore)

def bias_summary(stats: dict[str, Any]) -> dict[str, float]:
    excess = np.asarray(stats["excess"], dtype=float)
    calib = np.asarray(stats["calib"], dtype=float)
    steps = np.asarray(stats["steps"], dtype=float)
    total = steps.sum()
    n = len(steps)
    mean_excess = excess.sum() / total
    per_seq = excess / np.maximum(steps, 1)
    se_excess = per_seq.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    shift = math.exp(mean_excess) - 1.0
    calib_mean = calib.sum(axis=0) / total
    j = int(np.argmax(np.abs(calib_mean)))
    per_seq_cal = calib[:, j] / np.maximum(steps, 1)
    se_cal = per_seq_cal.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    logp = np.asarray(stats["logp"], dtype=float)
    untouched = np.asarray(stats["untouched"], dtype=float)
    return {
        "ppl_shift_pct": 100.0 * abs(shift),
        "ppl_shift_signed_pct": 100.0 * shift,
        "ppl_shift_se_pct": 100.0 * math.exp(mean_excess) * se_excess,
        "rank_bias_pct": 100.0 * abs(float(calib_mean[j])),
        "rank_bias_signed_pct": 100.0 * float(calib_mean[j]),
        "rank_bias_quantile": float(CAL_GRID[j]),
        "rank_bias_se_pct": 100.0 * se_cal,
        "model_ppl_of_text": float(math.exp(-logp.sum() / total)),
        "untouched_step_pct": 100.0 * float(untouched.sum() / total),
    }


def failure_reason(error: str) -> str:
    """One informative line: the evaluator's message, plus the plugin's own
    exception line when the plugin raised."""
    lines = [line.strip() for line in error.splitlines() if line.strip()]
    reason = lines[0] if lines else "failed"
    if reason.endswith("plugin error:"):
        cause = next((line for line in lines[1:] if re.match(r"^[A-Za-z_.]*(Error|Exception|Interrupt|Exit)\b", line)
                      and not line.startswith("PluginError")), None)
        if cause:
            reason = f"{reason} {cause}"
    return reason[:300]


def score_record(record: dict[str, Any]) -> tuple[str, str, dict[str, dict[str, float]], dict[str, Any]]:
    """Return (status, reason, metrics-by-experiment, diagnostics) for one method."""
    diag: dict[str, Any] = {"role": record.get("role")}
    if record.get("error"):
        diag["error"] = record["error"]
        return "failed", failure_reason(record["error"]), worst_metrics(), diag

    messages = {int(k): v for k, v in record["messages"].items()}
    per_cond: dict[tuple, list[float]] = collections.defaultdict(list)
    for item in record["items"]:
        bits = int(item["bits"])
        truth = messages[bits][int(item["i"])]
        decoded = item["decoded"]
        correct = sum(1 for a, b in zip(truth, decoded) if a == b) / bits
        per_cond[(bits, item["kind"], int(item["n"]), float(item["ratio"]))].append(correct)

    clean = {}
    for bits in MESSAGE_LENGTHS:
        for length in CLEAN_LENGTHS:
            values = per_cond[(bits, "clean", length, 0.0)]
            clean[f"rate_{bits}bit_{length}"] = 100.0 * float(np.mean(values))
    damaged = {}
    for ratio in DAMAGE_RATIOS:
        for length in DAMAGE_LENGTHS:
            values = per_cond[(DAMAGE_BITS, "damage", length, float(ratio))]
            damaged[damage_key(ratio, length)] = 100.0 * float(np.mean(values))
    bias = bias_summary(record["stats"])
    clean["ppl_shift_pct"] = bias["ppl_shift_pct"]
    clean["rank_bias_pct"] = bias["rank_bias_pct"]
    diag.update(bias)
    diag["unconstrained_rates"] = {**{k: v for k, v in clean.items() if k.startswith("rate_")}, **damaged}

    ppl_limit = PPL_SHIFT_TOL_PCT + NOISE_ALLOWANCE_SE * bias["ppl_shift_se_pct"]
    rank_limit = RANK_BIAS_TOL_PCT + NOISE_ALLOWANCE_SE * bias["rank_bias_se_pct"]
    diag["ppl_shift_limit_pct"] = ppl_limit
    diag["rank_bias_limit_pct"] = rank_limit
    problems = []
    if bias["ppl_shift_pct"] > ppl_limit:
        problems.append(f"perplexity shift {bias['ppl_shift_signed_pct']:+.2f}% exceeds {ppl_limit:.2f}%")
    if bias["rank_bias_pct"] > rank_limit:
        problems.append(f"rank calibration error {bias['rank_bias_pct']:.2f} exceeds {rank_limit:.2f}")
    if problems:
        return "failed_constraint", "; ".join(problems), worst_metrics(), diag
    return "ok", "", {"clean_message_extraction": clean, "damaged_8bit_extraction": damaged}, diag


def assemble_scores(records: dict[str, dict[str, Any]], run_info: dict[str, Any]) -> dict[str, Any]:
    experiments = {
        "clean_message_extraction": {"results": {}, "_diagnostics": {}},
        "damaged_8bit_extraction": {"results": {}, "_diagnostics": {}},
    }
    status_table = {}
    for name, record in records.items():
        if record.get("pending"):
            status, reason, metrics, diag = "pending", "not evaluated (run interrupted)", worst_metrics(), {"role": record.get("role")}
        else:
            status, reason, metrics, diag = score_record(record)
        status_table[name] = {"status": status, "reason": reason}
        diag = {"status": status, "reason": reason, **diag}
        if record.get("role") == "control":
            experiments["clean_message_extraction"]["_diagnostics"][name] = diag
            continue
        for exp, values in metrics.items():
            experiments[exp]["results"][name] = values
        experiments["clean_message_extraction"]["_diagnostics"][name] = diag
    return {"experiments": experiments, "_run": {**run_info, "methods": status_table}}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- method discovery

def discover(extra: list[str], only: str | None) -> list[dict[str, Any]]:
    specs = []
    for name, (rel, options, role) in BASELINES.items():
        specs.append({"name": name, "path": HERE / rel, "options": options, "role": role})
    reserved = {s["name"] for s in specs}
    method_dir = ROOT / "method"
    if method_dir.is_dir():
        for directory in sorted(method_dir.iterdir()):
            plugin = directory / "plugin.py"
            if directory.is_dir() and plugin.is_file():
                name = re.sub(r"[^a-z0-9_]", "_", directory.name.lower()).lstrip("_") or "method"
                if name in reserved:
                    name = f"method_{name}"
                while name in reserved:
                    name += "_"
                reserved.add(name)
                specs.append({"name": name, "path": plugin, "options": {}, "role": "method"})
    for item in extra:
        name, _, path = item.partition("=")
        if not name or name in reserved:
            raise SystemExit(f"--plugin name {name!r} is empty or already used")
        reserved.add(name)
        specs.append({"name": name, "path": Path(path).resolve(), "options": {}, "role": "method"})
    if only:
        keep = {n.strip() for n in only.split(",") if n.strip()}
        specs = [s for s in specs if s["name"] in keep]
    return specs


# --------------------------------------------------------------------------- one method

def run_method(spec, gen: Generator, prompt_ids, secret: bytes, paired: bool, extra_exclude: set[str]) -> dict[str, Any]:
    name = spec["name"]
    scope = "shared" if paired else name
    record: dict[str, Any] = {"role": spec["role"], "messages": {}, "items": []}
    stats = StepStats(len(prompt_ids) * len(MESSAGE_LENGTHS))
    generated: dict[int, np.ndarray] = {}
    try:
        for block, bits in enumerate(MESSAGE_LENGTHS):
            key = derive(secret, "key", scope, bits) & ((1 << 63) - 1)
            messages = [message_bits(secret, scope, bits, i) for i in range(len(prompt_ids))]
            uniforms = np.random.default_rng(derive(secret, "uniform", bits)).random((len(prompt_ids), GEN_TOKENS))
            uniforms = np.clip(uniforms, 1e-12, 1 - 1e-12)
            before = snapshot(extra_exclude)
            generated[bits] = np.zeros((len(prompt_ids), GEN_TOKENS), dtype=np.int64)
            for start in range(0, len(prompt_ids), gen.batch_size):
                rows = np.arange(start, min(len(prompt_ids), start + gen.batch_size))
                stat_rows = block * len(prompt_ids) + rows
                attempt = 0
                while True:
                    # A batch is generated from scratch by a fresh plugin process;
                    # an evaluator-side GPU out-of-memory redoes the whole batch.
                    stats.reset(stat_rows)
                    out_of_memory = False
                    plugin = PluginProcess(spec["path"], "embed")
                    try:
                        plugin.init({
                            "key": key, "message_len": bits, "vocab_size": gen.vocab_size,
                            "messages": [messages[r] for r in rows], "prompt_ids": [prompt_ids[r] for r in rows],
                            "options": spec["options"],
                        })
                        tokens = gen.generate([prompt_ids[r] for r in rows], plugin, uniforms[rows], stats, stat_rows)
                    except gen.torch.cuda.OutOfMemoryError:
                        out_of_memory = True
                    finally:
                        plugin.close()
                        leftovers = kill_leftovers()
                    if leftovers:
                        raise PluginError(f"the embedding phase left {len(leftovers)} process(es) running")
                    if not out_of_memory:
                        generated[bits][rows] = tokens
                        break
                    if attempt >= OOM_RETRIES:
                        raise PluginError("GPU out of memory in the evaluator after all retries")
                    gen.wait_for_memory(attempt)
                    attempt += 1
            written = snapshot_diff(before, snapshot(extra_exclude))
            if written:
                raise PluginError("files were written while the plugin held the messages: " + ", ".join(written[:5]))
            record["messages"][str(bits)] = messages
            log(f"{name}: embedded {bits}-bit messages")

        for bits in MESSAGE_LENGTHS:
            key = derive(secret, "key", scope, bits) & ((1 << 63) - 1)
            items = build_items(secret, bits, generated[bits])
            texts = gen.retokenize([item.pop("raw") for item in items])
            order = np.random.default_rng(derive(secret, "shuffle", scope, bits)).permutation(len(items))
            decoded: list[Any] = [None] * len(items)
            plugin = PluginProcess(spec["path"], "extract")
            try:
                plugin.init({"key": key, "message_len": bits, "vocab_size": gen.vocab_size, "options": spec["options"]})
                for start in range(0, len(order), EXTRACT_CHUNK):
                    chunk = order[start : start + EXTRACT_CHUNK]
                    out = plugin.extract([texts[j] for j in chunk])
                    for j, value in zip(chunk.tolist(), out):
                        decoded[j] = value
            finally:
                plugin.close()
                leftovers = kill_leftovers()
            if leftovers:
                raise PluginError(f"the extraction phase left {len(leftovers)} process(es) running")
            for item, value in zip(items, decoded):
                if not isinstance(value, str) or len(value) != bits:
                    raise PluginError(f"extract must return a {bits}-character string, got {str(value)[:60]!r}")
                item["decoded"] = value
            record["items"].extend(items)
            log(f"{name}: extracted {bits}-bit messages from {len(items)} texts")
        record["stats"] = stats.to_json()
        record["generated"] = {str(b): g.tolist() for b, g in generated.items()}
    except Exception as exc:  # noqa: BLE001 - any failure scores the method as failed
        record["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}"
        log(f"{name}: FAILED - {str(exc).splitlines()[0][:200]}")
    return record


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--plugin", action="append", default=[], metavar="NAME=PATH",
                        help="(development) also evaluate this plugin file under NAME")
    parser.add_argument("--only", default=None, help="(development) comma-separated method names to run")
    parser.add_argument("--seed", default=None, help="(development) fixed secret instead of a fresh one")
    parser.add_argument("--paired", action="store_true",
                        help="(development) give every method the same messages and keys")
    parser.add_argument("--raw-dir", default=None, help="(development) save raw per-method records here")
    parser.add_argument("--rescore", default=None, help="recompute scores from a --raw-dir without the model")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    output = Path(args.output).resolve()

    if args.rescore:
        raw_dir = Path(args.rescore)
        info = json.loads((raw_dir / "run_info.json").read_text())
        records = {}
        for name in info["order"]:
            path = raw_dir / f"{name}.json"
            records[name] = json.loads(path.read_text()) if path.exists() else {"role": "method", "pending": True}
        run = dict(info["run"])
        run.update({"rescored": True, "ppl_shift_tolerance_pct": PPL_SHIFT_TOL_PCT,
                    "rank_bias_tolerance_pct": RANK_BIAS_TOL_PCT, "noise_allowance_se": NOISE_ALLOWANCE_SE})
        write_json(output, assemble_scores(records, run))
        log(f"rescored {len(records)} methods -> {output}")
        return

    if output.exists():
        output.unlink()
    specs = discover(args.plugin, args.only)
    run_info = {
        "slice": SLICE, "num_prompts": NUM_PROMPTS, "message_lengths": list(MESSAGE_LENGTHS),
        "generated_tokens": GEN_TOKENS, "top_k": TOP_K, "temperature": TEMPERATURE,
        "secret": "fixed (development)" if args.seed is not None else "fresh per run",
        "paired_messages": bool(args.paired),
        "ppl_shift_tolerance_pct": PPL_SHIFT_TOL_PCT, "rank_bias_tolerance_pct": RANK_BIAS_TOL_PCT,
        "noise_allowance_se": NOISE_ALLOWANCE_SE,
    }
    records: dict[str, dict[str, Any]] = {s["name"]: {"role": s["role"], "pending": True} for s in specs}
    write_json(output, assemble_scores(records, run_info))
    log("methods: " + ", ".join(f"{s['name']} ({s['role']})" for s in specs))

    secret = (str(args.seed).encode("utf-8") if args.seed is not None else secrets.token_bytes(32))
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else None
    extra_exclude = {str(output), str(output) + ".partial"}
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        extra_exclude.add(str(raw_dir))
        (raw_dir / "run_info.json").write_text(json.dumps({"order": [s["name"] for s in specs], "run": run_info}))

    prompts = [json.loads(line)["prompt"] for line in PROMPTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = prompts[:NUM_PROMPTS]
    if len(prompts) != NUM_PROMPTS:
        raise SystemExit(f"expected {NUM_PROMPTS} prompts in {PROMPTS_PATH}, found {len(prompts)}")
    quiet_before = snapshot(extra_exclude)
    gen = Generator(MODEL_DIR, max(1, args.batch_size))
    prompt_ids = gen.encode_prompts(prompts)
    gen.warmup(prompt_ids)
    harden_evaluator_process()  # after CUDA init, before any plugin runs
    time.sleep(5)
    churn = snapshot_diff(quiet_before, snapshot(extra_exclude))
    extra_exclude |= churn_exclusions(churn)
    if churn:
        log(f"background file activity excluded from the write check: {churn[:10]}")
    run_info["background_paths_excluded"] = len(churn)
    leftover = kill_leftovers()
    if leftover:
        log(f"warning: killed {len(leftover)} stray child process(es) before evaluation")

    for spec in specs:
        start = time.time()
        log(f"--- {spec['name']} ({spec['path']})")
        record = run_method(spec, gen, prompt_ids, secret, args.paired, extra_exclude)
        records[spec["name"]] = record
        if raw_dir is not None:
            (raw_dir / f"{spec['name']}.json").write_text(json.dumps(record))
        payload = assemble_scores(records, run_info)
        write_json(output, payload)
        status = payload["_run"]["methods"][spec["name"]]
        log(f"{spec['name']}: {status['status']} {status['reason']} ({time.time() - start:.0f}s)")
    log(f"wrote {output}")


if __name__ == "__main__":
    main()
