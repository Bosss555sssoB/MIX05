"""Pinned Qwen source files and the original G12 benchmark control.

Only fetch() uses the network. Local checks and encoding never download anything.
No repository code or tokenizer code is executed.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

import numpy as np


_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
_ROOT = f"https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/{_REVISION}/"
_SHARDS = tuple(f"model-{i:05d}-of-00002.safetensors" for i in (1, 2))
_CHUNK = 1 << 20
_PATCH = np.dtype([("index", "<u4"), ("exponent", "u1")])


def _plan():
    path = Path(__file__).resolve().parents[1] / "plan.json"
    plan = json.loads(path.read_bytes())
    if plan["revision"] != _REVISION or sorted(plan["shards"]) != list(_SHARDS):
        raise ValueError("Unexpected revision or shard list in plan.json")
    return plan


def _files(plan):
    yield "config.json", 661, plan["config_sha256"]
    yield "tokenizer.json", 7_031_645, plan["tokenizer_sha256"]
    for name in _SHARDS:
        spec = plan["shards"][name]
        yield name, spec["bytes"], spec["sha256"]


def _check(path, size, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing regular file: {path}")
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path.name}, expected {size} bytes")
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def validate(folder: Path) -> None:
    """Check all four original files locally. Raise on missing or changed data."""
    for name, size, sha in _files(_plan()):
        _check(Path(folder) / name, size, sha)


class _HubRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        allowed = any(host == d or host.endswith("." + d)
                      for d in ("huggingface.co", "hf.co"))
        if (url.scheme != "https" or not allowed or url.port not in (443, None)
                or url.username is not None or url.password is not None):
            raise ValueError("Refusing redirect outside Hugging Face HTTPS hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@contextmanager
def _publish(path, size, sha):
    # Link only a fully verified file. Never replace an existing destination.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".part", delete=False) as out:
        temp = Path(out.name)
        try:
            yield out
            out.flush()
            os.fsync(out.fileno())
            out.close()
            _check(temp, size, sha)
            os.link(temp, path)
        finally:
            out.close()
            temp.unlink(missing_ok=True)


def fetch(folder: Path) -> None:
    """Explicitly download missing files. Existing files must match the release."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    opener = build_opener(_HubRedirects())
    for name, size, sha in _files(_plan()):
        path = folder / name
        if os.path.lexists(path):
            _check(path, size, sha)
            continue
        print(f"Downloading {name} ({size:,} bytes)", file=sys.stderr, flush=True)
        request = Request(_ROOT + name, headers={"Accept-Encoding": "identity"})
        with opener.open(request, timeout=120) as response:
            if response.status != 200:
                raise ValueError(f"Expected a complete download for {name}")
            length = response.getheader("Content-Length")
            if length is not None and int(length) != size:
                raise ValueError(f"Unexpected download length for {name}")
            with _publish(path, size, sha) as out:
                remaining = size
                while remaining:
                    data = response.read(min(remaining, _CHUNK))
                    if not data:
                        raise EOFError(f"Incomplete download of {name}")
                    out.write(data)
                    remaining -= len(data)
                if response.read(1):
                    raise ValueError(f"Download exceeded expected size for {name}")


def _read(src, length):
    data = src.read(length)
    if len(data) != length:
        raise EOFError("Short read from safetensors shard")
    return data


def _chunks(src, n):
    for i in range(0, n, _CHUNK // 2):
        data = _read(src, min(_CHUNK, 2 * (n - i)))
        yield i, np.frombuffer(data, dtype="<u2")


def _layout(folder, plan):
    # Key order, original header bytes and compact JSON are part of G12's hash.
    shards, blocks, jobs = {}, {}, []
    offset = 0
    for name in _SHARDS:
        spec = plan["shards"][name]
        with (folder / name).open("rb") as src:
            prefix = _read(src, 8)
            length, = struct.unpack("<Q", prefix)
            if length > 64 << 20:
                raise ValueError("Oversized safetensors header")
            header = prefix + _read(src, length)
            meta = json.loads(header[8:])
            meta.pop("__metadata__", None)
            shards[name] = dict(bytes=spec["bytes"],
                                header_b64=base64.b64encode(header).decode("ascii"),
                                sha256=spec["sha256"])
            for key, entry in sorted(meta.items(), key=lambda p: p[1]["data_offsets"][0]):
                lo, hi = entry["data_offsets"]
                shape = entry["shape"]
                n = math.prod(shape)
                start = len(header) + lo
                if (entry["dtype"] != "BF16" or key in blocks or len(shape) not in (1, 2)
                        or not 0 < n < 2**32 or hi - lo != n * 2 or src.tell() != start
                        or len(header) + hi > spec["bytes"]):
                    raise ValueError(f"Invalid BF16 layout for {key}")
                mode = int(len(shape) == 2)
                params = None
                if mode:
                    if n % 2:
                        raise ValueError("G12 requires an even matrix size")
                    hist = np.zeros(256, dtype=np.int64)
                    for _, words in _chunks(src, n):
                        hist += np.bincount((words >> 7) & 255, minlength=256)
                    sums = np.r_[0, hist.cumsum()]
                    windows = sums[16:] - sums[:-16]
                    base = int(windows.argmax())
                    count = n - int(windows[base])
                    params = base, count
                    size = 5 + n + n // 2 + 5 * count
                else:
                    size = 2 * n
                    src.seek(size, os.SEEK_CUR)
                blocks[key] = dict(mode=mode, offset=offset, bytes=size, shape=shape)
                jobs.append((name, start, n, offset, params))
                offset += size
            if src.tell() != spec["bytes"]:
                raise ValueError(f"Unaccounted bytes in {name}")
    meta = json.dumps(dict(shards=shards, tensors=blocks), ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()
    return struct.pack("<8sQ", b"G12BF16!", len(meta)) + meta, jobs, offset


def _matrix(src, out, start, n, base, expected):
    out.seek(start)
    out.write(struct.pack("<BI", base, expected))
    low = start + 5
    patches = low + n + n // 2
    count = 0
    for i, words in _chunks(src, n):
        exponent = ((words >> 7) & 255).astype("u1")
        delta = exponent - np.uint8(base)
        hits = np.flatnonzero(delta > 15)
        if hits.size:
            if count + hits.size > expected:
                raise ValueError("Matrix changed during encoding")
            patch = np.empty(hits.size, dtype=_PATCH)
            patch["index"] = hits + i
            patch["exponent"] = exponent[hits]
            out.seek(patches + 5 * count)
            out.write(patch.tobytes())
            count += hits.size
            delta[hits] = 0
        out.seek(low + i)
        out.write(((words & 127) | ((words >> 8) & 128)).astype("u1").tobytes())
        out.seek(low + n + i // 2)
        out.write((delta[::2] | (delta[1::2] << 4)).tobytes())
    if count != expected:
        raise ValueError("Incorrect G12 exception count")


def encode_g12(folder: Path) -> Path:
    """Build the original G12 control locally, or verify an existing copy."""
    folder = Path(folder)
    plan = _plan()
    dest = folder / "q12.bfl"
    spec = plan["formats"]["q12"]
    validate(folder)
    if os.path.lexists(dest):
        _check(dest, spec["bytes"], spec["sha256"])
        return dest
    print("Scanning BF16 exponent histograms", file=sys.stderr, flush=True)
    prefix, jobs, payload = _layout(folder, plan)
    if len(prefix) + payload != spec["bytes"]:
        raise ValueError("G12 size does not match the release plan")
    with _publish(dest, spec["bytes"], spec["sha256"]) as out:
        out.write(prefix)
        for name in _SHARDS:
            print(f"Encoding {name}", file=sys.stderr, flush=True)
            with (folder / name).open("rb") as src:
                for source, start, n, offset, params in jobs:
                    if source != name:
                        continue
                    src.seek(start)
                    at = len(prefix) + offset
                    if params is not None:
                        _matrix(src, out, at, n, *params)
                    else:
                        out.seek(at)
                        for _, words in _chunks(src, n):
                            out.write(words.tobytes())
    return dest
