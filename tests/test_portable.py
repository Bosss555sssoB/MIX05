"""CPU-only tests for the standalone safetensors storage path."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import numpy as np
import portable as p


def fixture():
    # Preserve all BF16 bit patterns, including signed zeros and NaN payloads.
    head = {"other": {"shape": [3], "dtype": "U8", "data_offsets": [0, 3]},
            "weights": {"shape": [65536], "dtype": "BF16",
                        "data_offsets": [3, 131075]},
            "__metadata__": {"note": "utf-8: Δ"}}
    payload = json.dumps(head, ensure_ascii=False).encode()
    payload += b" " * (-len(payload) % 8)
    return (len(payload).to_bytes(8, "little") + payload + b"xyz"
            + np.arange(65536, dtype="<u2").tobytes())


class Portable(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "a.safetensors"
        self.src.write_bytes(fixture())
        self.arc = self.root / "weights.bin"
        self.dst = self.root / "restored"

    def test_single(self):
        info = p.pack(self.src, self.arc)
        self.assertEqual(info["archive_sha256"], hashlib.sha256(self.arc.read_bytes()).hexdigest())
        self.assertEqual(p.unpack(self.arc), info)
        self.assertEqual(p.unpack(self.arc, self.dst), info)
        self.assertEqual(self.dst.read_bytes(), fixture())
        with self.assertRaises(FileExistsError):
            p.pack(self.src, self.arc)
        with self.assertRaises(FileExistsError):
            p.unpack(self.arc, self.dst)

    def test_shards(self):
        (self.root / "b.safetensors").write_bytes(fixture())
        (self.root / "extra.json").write_text("{}")
        self.assertEqual(p.pack(self.root, self.arc)["files"], 2)
        p.unpack(self.arc, self.dst)
        self.assertEqual(sorted(x.name for x in self.dst.iterdir()),
                         ["a.safetensors", "b.safetensors"])
        for path in self.dst.iterdir():
            self.assertEqual(path.read_bytes(), fixture())

    def test_split(self):
        data = np.full(p.CHUNK // 2, 0xBF81, dtype="<u2").tobytes()
        mode, payload = p.encode(data, True)
        self.assertEqual(mode, 2)
        self.assertEqual(p.decode(mode, payload, len(data)), data)

    def test_corruption(self):
        p.pack(self.src, self.arc)
        data = self.arc.read_bytes()
        with self.assertRaises(ValueError):
            p.unpack(self.arc, self.dst, max_bytes=1024)
        bad = bytearray(data)
        bad[-33] ^= 1
        for blob in (data[:-1], data + b"x", bad, data[:-32] + bytes(32)):
            self.arc.write_bytes(blob)
            with self.assertRaises(ValueError):
                p.unpack(self.arc, self.dst)
            self.assertFalse(self.dst.exists())

    def test_bounds(self):
        for name in ("..", "/a", "../a", "C:bad", "a\\b", "x\0y", "CON.txt"):
            with self.assertRaises(ValueError):
                p.filename(name)
        for data in (zlib.compress(bytes(100000)), zlib.compress(bytes(10)) + b"x"):
            with self.assertRaises(ValueError):
                p.decode(1, data, 10)
        head = p.HEADER.pack(p.MAGIC, 1, 1) + p.ENTRY.pack(16, 200)
        self.arc.write_bytes(head + b"../x.safetensors")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            p.unpack(self.arc, self.dst)
        self.assertFalse(self.dst.exists())
