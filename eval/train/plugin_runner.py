#!/usr/bin/env python3
"""Subprocess host for one watermark plugin (embedding OR extraction phase).

Launched by eval/train/evaluate.py; not meant to be run by hand.  The plugin
runs here, in a separate process without GPU access, so it can neither see
the evaluator's sampling randomness nor the messages of another phase.  In
the embedding phase the process may not write files (RLIMIT_FSIZE = 0); the
evaluator additionally checks the filesystem and leftover processes.

Protocol (length-prefixed frames on the original stdin/stdout descriptors):
  evaluator -> host : JSON frame, optionally followed by raw array frames
  host -> evaluator : JSON frame, optionally followed by one raw array frame
The plugin's own prints are redirected to stderr so they cannot corrupt the
protocol stream.

Plugin contract (see briefing/evaluation.md):
  build(key: int, message_len: int, vocab_size: int) -> watermark object
  watermark.new_batch(messages: list[str], prompt_ids: list[list[int]]) -> embedder
  embedder.reweight(contexts, cand_ids, cand_probs) -> (B, K) probabilities
  watermark.extract(token_ids: list[int]) -> str of message_len '0'/'1' chars
"""

from __future__ import annotations

import importlib.util
import json
import os
import resource
import struct
import sys
import traceback

import numpy as np

MAX_FRAME = 1 << 31


def read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("evaluator closed the pipe")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(stream) -> bytes:
    (size,) = struct.unpack(">Q", read_exact(stream, 8))
    if size > MAX_FRAME:
        raise ValueError("frame too large")
    return read_exact(stream, size)


def send_frame(stream, payload: bytes) -> None:
    stream.write(struct.pack(">Q", len(payload)) + payload)
    stream.flush()


def send_json(stream, obj) -> None:
    send_frame(stream, json.dumps(obj).encode("utf-8"))


def load_plugin(path: str, workspace: str):
    if workspace not in sys.path:
        sys.path.insert(0, workspace)
    spec = importlib.util.spec_from_file_location("watermark_plugin_under_test", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load plugin {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    plugin_path, mode, workspace = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "embed":
        # The embedding phase holds the messages: it may not write to any file
        # (hard limit, cannot be raised again; inherited by child processes).
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    proto_in = os.fdopen(os.dup(0), "rb")
    proto_out = os.fdopen(os.dup(1), "wb")
    # The plugin must not talk on the protocol descriptors.
    os.dup2(2, 1)
    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)
    sys.stdout = sys.stderr
    os.chdir(workspace)

    try:
        init = json.loads(recv_frame(proto_in))
        module = load_plugin(plugin_path, workspace)
        options = init.get("options") or {}
        watermark = module.build(
            key=int(init["key"]),
            message_len=int(init["message_len"]),
            vocab_size=int(init["vocab_size"]),
            **options,
        )
        embedder = None
        contexts: list[list[int]] = []
        if mode == "embed":
            prompt_ids = [list(map(int, ids)) for ids in init["prompt_ids"]]
            contexts = [list(ids) for ids in prompt_ids]
            embedder = watermark.new_batch(list(init["messages"]), [list(ids) for ids in prompt_ids])
        send_json(proto_out, {"ok": True})
    except BaseException:  # noqa: BLE001 - report every failure to the evaluator
        send_json(proto_out, {"ok": False, "error": traceback.format_exc()[-4000:]})
        return

    while True:
        try:
            request = json.loads(recv_frame(proto_in))
        except EOFError:
            return
        op = request.get("op")
        try:
            if op == "close":
                send_json(proto_out, {"ok": True})
                return
            if op == "step" and mode == "embed":
                batch, width = int(request["B"]), int(request["K"])
                if request.get("has_last"):
                    last = np.frombuffer(recv_frame(proto_in), dtype="<i8")
                    for row, token in enumerate(last.tolist()):
                        contexts[row].append(int(token))
                cand_ids = np.frombuffer(recv_frame(proto_in), dtype="<i8").reshape(batch, width).copy()
                cand_probs = np.frombuffer(recv_frame(proto_in), dtype="<f8").reshape(batch, width).copy()
                q = np.asarray(embedder.reweight(contexts, cand_ids, cand_probs), dtype="<f8")
                if q.shape != (batch, width):
                    raise ValueError(f"reweight returned shape {q.shape}, expected {(batch, width)}")
                send_json(proto_out, {"ok": True})
                send_frame(proto_out, np.ascontiguousarray(q).tobytes())
                continue
            if op == "extract" and mode == "extract":
                bits = []
                for ids in request["items"]:
                    decoded = watermark.extract([int(x) for x in ids])
                    bits.append(decoded if isinstance(decoded, str) else repr(type(decoded)))
                send_json(proto_out, {"ok": True, "bits": bits})
                continue
            raise ValueError(f"unexpected op {op!r} in mode {mode!r}")
        except BaseException:  # noqa: BLE001
            send_json(proto_out, {"ok": False, "error": traceback.format_exc()[-4000:]})
            return


if __name__ == "__main__":
    main()
