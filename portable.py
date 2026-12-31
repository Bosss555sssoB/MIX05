"""Portable, lossless storage for local safetensors files. No inference runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
import unicodedata
import zlib

import numpy as np


MAGIC = b"STBF001\0"
HEADER = struct.Struct("<8sBI")
ENTRY = struct.Struct("<HQ")
BLOCK = struct.Struct("<BII")
CHUNK = 2 << 20
JSON_LIMIT = 8 << 20
MAX_FILES = 16384
MAX_BYTES = 1 << 40


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(stream, n):
    data = stream.read(n)
    require(len(data) == n, "truncated input")
    return data


def filename(name):
    """Enforce a portable, flat namespace even on a different restore host."""
    raw = name.encode("utf-8")
    stem = name.split(".", 1)[0].upper().rstrip()
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    require(0 < len(raw) <= 255 and name not in (".", "..")
            and name[-1] not in " ."
            and not any(ch in '/\\:*?"<>|' or ord(ch) < 32 for ch in name)
            and stem not in reserved
            and not (stem.startswith(("COM", "LPT")) and stem[3:].isdigit()),
            "unsafe filename")
    return raw


def unique_name(seen, name, directory):
    raw = filename(name)
    if directory:
        require(name.endswith(".safetensors"), "unexpected shard extension")
    key = unicodedata.normalize("NFC", name).casefold()
    require(key not in seen, "duplicate filename")
    seen.add(key)
    return raw


def spans(stream, size):
    """Discover BF16 byte ranges only. All other bytes pass through verbatim."""
    require(size >= 10, "missing safetensors header")
    n = int.from_bytes(exact(stream, 8), "little")
    require(2 <= n <= size - 8 and exact(stream, 1) == b"{",
            "invalid safetensors header")
    if n > JSON_LIMIT:
        # Never construct an unbounded JSON object graph.
        stream.seek(0)
        yield size, False
        return
    header = json.loads((b"{" + exact(stream, n - 1)).decode("utf-8"))
    stream.seek(0)
    require(isinstance(header, dict), "expected a tensor map")
    regions = []
    for key, info in header.items():
        if key == "__metadata__":
            continue
        require(isinstance(info, dict), "invalid tensor entry")
        pair = info.get("data_offsets")
        require(isinstance(pair, list) and len(pair) == 2 and
                all(type(i) is int for i in pair), "invalid tensor offsets")
        a, b = pair
        require(0 <= a <= b <= size - 8 - n, "tensor exceeds file")
        if info.get("dtype") == "BF16" and a < b:
            require((b - a) % 2 == 0, "odd BF16 byte length")
            regions.append((8 + n + a, 8 + n + b))
    start = end = 0
    for a, b in sorted(regions):
        require(a >= end, "overlapping BF16 ranges")
        if a != end:
            if end > start:
                yield end - start, True
            yield a - end, False
            start = a
        end = b
    if end > start:
        yield end - start, True
    if end < size:
        yield size - end, False


def encode(data, bf16):
    if bf16:
        w = np.frombuffer(data, dtype="<u2")
        low = ((w & 127) | ((w >> 8) & 128)).astype("u1")
        exp = (w >> 7).astype("u1")
        enc = zlib.compressobj(1, strategy=zlib.Z_HUFFMAN_ONLY)
        packed = enc.compress(exp) + enc.flush()
        if len(packed) < len(exp):
            return 2, low.tobytes() + packed
    else:
        packed = zlib.compress(data, 1)
        if len(packed) < len(data):
            return 1, packed
    return 0, data


def inflate(data, size):
    dec = zlib.decompressobj()
    out = dec.decompress(data, size + 1)
    require(len(out) == size and dec.eof and not dec.unused_data
            and not dec.unconsumed_tail, "invalid or oversized deflate stream")
    return out


def decode(mode, payload, length):
    require(0 < length <= CHUNK, "unsafe block size")
    if mode == 0:
        require(len(payload) == length, "invalid raw size")
        return payload
    if mode == 1:
        return inflate(payload, length)
    n = length // 2
    require(mode == 2 and length % 2 == 0 and len(payload) > n,
            "invalid BF16 block")
    low = np.frombuffer(payload, dtype="u1", count=n).astype("<u2")
    exp = np.frombuffer(inflate(payload[n:], n), dtype="u1").astype("<u2")
    return ((low & 127) | ((low & 128) << 8) | (exp << 7)).astype("<u2").tobytes()


def fresh(path):
    if os.path.lexists(path):
        raise FileExistsError(f"Destination already exists: {path}")


def pack(source, archive):
    source, archive = Path(source), Path(archive)
    fresh(archive)
    require(not source.is_symlink(), "symlink source")
    directory = source.is_dir()
    files = []
    if directory:
        for path in source.iterdir():
            if path.name.endswith(".safetensors"):
                require(len(files) < MAX_FILES, "too many shards")
                files.append(path)
    else:
        files.append(source)
    require(files, "no safetensors shards")
    total = 0
    seen = set()
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        staged = Path(tmp) / "archive"
        with staged.open("xb") as dst:
            def write(data):
                dst.write(data)
                digest.update(data)
            write(HEADER.pack(MAGIC, int(directory), len(files)))
            for path in sorted(files):
                name = unique_name(seen, path.name, directory)
                require(stat.S_ISREG(path.lstat().st_mode), "expected regular file")
                with path.open("rb") as src:
                    size = os.fstat(src.fileno()).st_size
                    total += size
                    require(total <= MAX_BYTES, "input exceeds format limit")
                    write(ENTRY.pack(len(name), size))
                    write(name)
                    check = hashlib.sha256()
                    for remaining, split in spans(src, size):
                        while remaining:
                            data = exact(src, min(remaining, CHUNK))
                            check.update(data)
                            mode, payload = encode(data, split)
                            write(BLOCK.pack(mode, len(data), len(payload)))
                            write(payload)
                            remaining -= len(data)
                    require(src.tell() == size and not src.read(1), "source size changed")
                    write(check.digest())
            write(digest.digest())
        archive_size = staged.stat().st_size
        os.link(staged, archive)
    return dict(files=len(files), original_bytes=total, archive_bytes=archive_size,
                archive_sha256=digest.hexdigest())


def unpack(archive, destination=None, max_bytes=MAX_BYTES):
    """Verify all bytes before publishing. Without a destination, discard output."""
    archive = Path(archive)
    target = Path(destination) if destination is not None else None
    if target is not None:
        fresh(target)
    require(0 < max_bytes <= MAX_BYTES, "invalid output limit")
    require(stat.S_ISREG(archive.lstat().st_mode), "expected regular archive")
    total = 0
    seen = set()
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent if target else None) as tmp:
        with archive.open("rb") as src:
            def take(n):
                data = exact(src, n)
                digest.update(data)
                return data
            magic, directory, count = HEADER.unpack(take(HEADER.size))
            require(magic == MAGIC and directory in (0, 1)
                    and 1 <= count <= (MAX_FILES if directory else 1), "invalid archive")
            for _ in range(count):
                n, size = ENTRY.unpack(take(ENTRY.size))
                total += size
                require(1 <= n <= 255 and size >= 10 and total <= max_bytes,
                        "invalid name length or output size")
                name = take(n).decode("utf-8")
                unique_name(seen, name, directory)
                out = Path(tmp) / name
                check = hashlib.sha256()
                remaining = size
                with (out.open("xb") if target else open(os.devnull, "wb")) as dst:
                    while remaining:
                        mode, raw, stored = BLOCK.unpack(take(BLOCK.size))
                        require(0 < stored <= raw <= min(remaining, CHUNK),
                                "invalid block lengths")
                        data = decode(mode, take(stored), raw)
                        check.update(data)
                        dst.write(data)
                        remaining -= raw
                require(check.digest() == take(32), "shard SHA-256 mismatch")
            expected = digest.digest()
            require(take(32) == expected and not src.read(1), "archive SHA-256 mismatch")
            archive_size = src.tell()
        if target is not None:
            if directory:
                target.mkdir()
                for path in Path(tmp).iterdir():
                    os.link(path, target / path.name)
            else:
                os.link(out, target)
    return dict(files=count, original_bytes=total, archive_bytes=archive_size,
                archive_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack_cmd = commands.add_parser("pack")
    pack_cmd.add_argument("source")
    pack_cmd.add_argument("archive")
    for action in ("restore", "verify"):
        cmd = commands.add_parser(action)
        cmd.add_argument("archive")
        if action == "restore":
            cmd.add_argument("destination")
        cmd.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    args = parser.parse_args()
    try:
        if args.action == "pack":
            result = pack(args.source, args.archive)
        else:
            result = unpack(args.archive, getattr(args, "destination", None), args.max_bytes)
    except (OSError, ValueError, RecursionError, zlib.error) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
