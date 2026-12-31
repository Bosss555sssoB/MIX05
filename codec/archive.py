"""Build the pinned M4MIX005 archive directly from the two original shards."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

from .inputs import _check, _plan, validate

BASE = Path(__file__).resolve().parent
HEADER = 229376
CHUNK = 4 << 20


def encode_tensor(data, rec, key):
    import numpy as np
    from .direct import encode_direct
    from .rank import encode_rank

    mode = rec["mode"]
    if mode == 0:
        return data
    words = np.frombuffer(data, dtype="<u2").reshape(rec["shape"])
    if mode in (10, 11):
        parts = key.split(".")
        return encode_rank(words, int(parts[2]), parts[4].split("_")[0])
    return encode_direct(words, mode)


def header(meta):
    doc = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode()
    if len(doc) > HEADER - 16:
        raise ValueError("Header is too large")
    return struct.pack("<8sQ", b"M4MIX005", HEADER-16) + doc.ljust(HEADER-16, b" ")


def pack(folder):
    """Reuse only finished blocks whose exact bytes match the public manifest."""
    if not __debug__ or sys.byteorder != "little":
        raise RuntimeError("Enable Python assertions and use a little-endian host")
    root = Path(folder)
    plan = _plan()
    spec = plan["formats"]["mix"]
    dest = root / spec["name"]
    if os.path.lexists(dest):
        _check(dest, spec["bytes"], spec["sha256"])
        print("Existing archive verified", dest)
        return dest
    validate(root)
    index = json.loads((BASE / "index.json").read_bytes())
    meta = {"shards": {}, "tensors": {}}
    scratch = root / ".mix05.partial"
    if scratch.is_symlink() or (scratch.exists() and scratch.stat().st_nlink != 1):
        raise ValueError("Unsafe partial archive path")
    exists = scratch.is_file()
    have = scratch.stat().st_size if exists else 0
    if shutil.disk_usage(root).free < spec["bytes"] - have + (64 << 20):
        raise RuntimeError("Need room for a 3.99 GB archive.")
    with scratch.open("r+b" if exists else "x+b") as out:
        import fcntl
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in plan["shards"]:
            with (root/name).open("rb") as src:
                first = src.read(8)
                raw = src.read(int.from_bytes(first, "little"))
                meta["shards"][name] = base64.b64encode(first + raw).decode("ascii")
                tensors = json.loads(raw)
                tensors.pop("__metadata__", None)
                start = 0
                for key, t in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
                    if (root/"STOP").exists():
                        raise SystemExit("Stopped before the next tensor. Delete the STOP marker to resume.")
                    rec = index[key]
                    lo, hi = t["data_offsets"]
                    if lo != start or hi <= lo or t["dtype"] != "BF16" or t["shape"] != rec["shape"]:
                        raise ValueError(f"Unexpected tensor layout: {key}")
                    start = hi
                    data = src.read(hi-lo)
                    offset, size = HEADER + rec["offset"], rec["bytes"]
                    out.seek(offset)
                    ready = (have >= offset + size and
                             hashlib.sha256(out.read(size)).hexdigest() == rec["sha256"])
                    if not ready:
                        packet = encode_tensor(data, rec, key)
                        if len(packet) != size or hashlib.sha256(packet).hexdigest() != rec["sha256"]:
                            raise ValueError(f"Encoder mismatch for {key} ({len(packet)} bytes, expected {size}). "
                                             "Use the pinned NumPy and Apple Silicon environment.")
                        out.seek(offset)
                        out.write(packet)
                        del packet
                    out.seek(offset + size)
                    out.write(bytes(-size % 8))
                    out.flush()
                    del data
                    meta["tensors"][key] = {k:v for k,v in rec.items() if k != "sha256"}
                    count = len(meta["tensors"])
                    if count == 1 or count % 16 == 0 or count == len(index):
                        print(f"{count}/{len(index)} tensors checked", flush=True)
        if set(index) != set(meta["tensors"]) or out.tell() != spec["bytes"]:
            raise ValueError("Incomplete checkpoint")
        out.truncate()
        out.seek(0)
        out.write(header(meta))
        out.flush()
        os.fsync(out.fileno())
        _check(scratch, spec["bytes"], spec["sha256"])
        os.link(scratch, dest)
    scratch.unlink()
    print("MIX05 SHA-256 verified", dest)
    return dest


def restore(folder, target=None, mode="mix"):
    """Restore in an independent process. Verify SHA and optionally byte-compare originals."""
    import subprocess
    folder = Path(folder)
    plan = _plan()
    spec = plan["formats"][mode]
    archive = folder / spec["name"]
    _check(archive, spec["bytes"], spec["sha256"])
    decoder = BASE / ("decode.py" if mode == "mix" else "g12_decode.py")
    if target is not None:
        target = Path(target)
        target.mkdir(parents=True, exist_ok=False)
    for name, rec in plan["shards"].items():
        with tempfile.TemporaryDirectory(dir=target or folder) as tmp:
            out = Path(tmp)/name
            with out.open("xb") as f:
                subprocess.run([sys.executable, "-I", "-B", decoder, archive, name], stdout=f, check=True)
            _check(out, rec["bytes"], rec["sha256"])
            if target is None:
                subprocess.run(["cmp", out, folder/name], check=True)
            else:
                os.link(out, target/name)
        print(name, rec["sha256"], "cmp OK" if target is None else "restored", flush=True)
