"""CPU checks by default. Set MIX05_TEST_METAL=1 on supported hardware."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from codec.decode import decode
from mix05_metal import PackedMatrix, _prepare


def weights(h, d):
    a = np.random.default_rng(42).standard_normal((h, d)).astype("f4")
    return (a.view("u4") >> 16).astype("u2")


class MatrixCPU(unittest.TestCase):
    def test_roundtrip(self):
        w = weights(5, 6656)
        w[0, :6] = [0, 32768, 1, 0x807f, 0x7f7f, 0xff7f]
        shape, packet = _prepare(w, True)
        self.assertEqual(shape, w.shape)
        self.assertEqual(packet[:8], b"BF8DIR07")
        self.assertEqual(decode(packet).tobytes(), w.tobytes())
        self.assertEqual(_prepare(w, False)[1], w.tobytes())

    def test_invalid(self):
        with self.assertRaises(TypeError):
            PackedMatrix(b"BF8DIR07")
        with self.assertRaises(TypeError):
            PackedMatrix(np.zeros((1, 256), "f4"))
        for shape in [(0, 256), (1, 0), (1, 128), (2, 65792)]:
            with self.assertRaises(ValueError):
                PackedMatrix(np.zeros(shape, "u2"))
        with self.assertRaises(ValueError):
            PackedMatrix(np.full((1, 256), 0x7f80, "u2"))

    def test_verification_precedes_upload(self):
        w = weights(2, 256)
        with patch("mix05_metal.decode", return_value=w ^ 1), patch("mix05_metal._bridge") as gpu:
            with self.assertRaisesRegex(RuntimeError, "CPU reconstruction"):
                PackedMatrix(w)
            gpu.assert_not_called()


@unittest.skipUnless(os.getenv("MIX05_TEST_METAL") == "1", "opt-in Metal test")
class MatrixMetal(unittest.TestCase):
    def test_bitwise(self):
        rng = np.random.default_rng(21)
        for h, d in [(1, 256), (5, 768), (128, 6656)]:
            w = weights(h, d)
            with PackedMatrix(w) as matrix, PackedMatrix(w, packed=False) as raw:
                self.assertEqual(raw.nbytes, w.nbytes)
                self.assertEqual(matrix.shape, w.shape)
                if h == 128:
                    self.assertLess(matrix.nbytes, raw.nbytes)
                for _ in range(3):
                    x = rng.standard_normal(d).astype("f4")
                    y = matrix.matvec(x)
                    self.assertEqual(y.tobytes(), raw.matvec(x).tobytes())
                x.fill(0)
                x[-1] = 1
                expected = w[:, -1].astype("u4") << 16
                self.assertEqual(matrix.matvec(x).tobytes(), expected.tobytes())
                with self.assertRaises(TypeError):
                    matrix.matvec(x.astype("f8"))
                with self.assertRaises(ValueError):
                    matrix.matvec(x[:-1])
            matrix.close()
            with self.assertRaises(RuntimeError):
                matrix.matvec(x)
