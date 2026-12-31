"""Optional synthetic checks. These tests use no downloaded weights."""
import gc
import unittest
import weakref

import numpy as np

try:
    import torch
except ModuleNotFoundError as e:
    if e.name != "torch":
        raise
    torch = None

if torch is not None:
    from mix05_torch import PackedLinear, compress_model


@unittest.skipIf(torch is None, "optional PyTorch adapter requires torch")
class AdapterTests(unittest.TestCase):
    def linear(self, width=65, rows=33, bias=True):
        return torch.nn.Linear(width, rows, bias=bias, dtype=torch.bfloat16).eval()

    def test_inference_and_bytes(self):
        model = torch.nn.Sequential(self.linear(), self.linear(33, 17, False)).eval()
        original = [layer.weight.detach().clone() for layer in model]
        bias = model[0].bias
        old = weakref.ref(model[0].weight)
        with torch.inference_mode():
            x = torch.randn(2, 3, 65, dtype=torch.bfloat16)
            expected = model(x)
        model, report = compress_model(model)
        gc.collect()
        self.assertIsNone(old())
        self.assertIs(model[0].bias, bias)
        self.assertIsNone(model[1].bias)
        self.assertEqual(report["packed_layers"], 2)
        self.assertEqual(report["original_bytes"], sum(2 * w.numel() for w in original))
        self.assertEqual(report["stored_bytes"], sum(b.numel() for b in model.buffers()))
        self.assertGreater(report["saved_bytes"], 0)
        self.assertEqual(set(model.state_dict()), {"0.bias", "0.packed_weight", "1.packed_weight"})
        for layer, w in zip(model, original):
            self.assertIsInstance(layer, PackedLinear)
            self.assertTrue(torch.equal(w.view(torch.int16), layer.unpack_weight().view(torch.int16)))
        with torch.inference_mode():
            self.assertTrue(torch.equal(expected.view(torch.int16), model(x).view(torch.int16)))
        self.assertEqual(compress_model(model)[1]["packed_layers"], 0)

    def test_every_bf16_pattern_and_chunk_boundary(self):
        layer = self.linear(1025, 705, False)
        data = np.full(layer.weight.numel(), 0x3f80, dtype=np.uint16)
        # Each possible bit pattern including signed zeros, infinities, NaNs,
        # and subnormals, mixed with many cheap words to keep packing worthwhile.
        data[:65536] = np.arange(65536, dtype=np.uint16)
        data[(1 << 19)-1:(1 << 19)+1] = [0xff81, 1]
        data[-1] = 0x8000
        src = torch.from_numpy(data.view(np.int16)).reshape(layer.weight.shape)
        with torch.no_grad():
            layer.weight.view(torch.int16).copy_(src)
        layer, info = compress_model(layer)
        self.assertEqual(info["packed_layers"], 1)
        self.assertTrue(torch.equal(layer.unpack_weight().view(torch.int16), src))

    def test_tied_modules_and_storage(self):
        nn = torch.nn
        a, b = self.linear(), self.linear()
        b.weight = a.weight
        c = self.linear()
        d = self.linear()
        e = self.linear()
        f = self.linear()
        f.weight = nn.Parameter(e.weight.detach())
        model = nn.ModuleList([a, b, c, c, d, e, f]).eval()
        model.register_buffer("alias", d.weight.detach().view(-1)[:2])
        result, info = compress_model(model)
        self.assertEqual(info["packed_layers"], 0)
        self.assertEqual(len(info["skipped"]), 7)
        self.assertIs(result[0].weight, result[1].weight)
        self.assertIs(result[2], result[3])
        self.assertIs(result[4], d)

    def test_skips_and_guards(self):
        nn = torch.nn
        class Derived(nn.Linear):
            pass
        hooked = self.linear()
        hooked.register_forward_hook(lambda *_: None)
        layers = nn.ModuleList([nn.Linear(32, 32), self.linear(1, 1), hooked,
                                Derived(32, 32, dtype=torch.bfloat16),
                                nn.Linear(32, 32, device="meta", dtype=torch.bfloat16)])
        with self.assertRaises(ValueError):
            compress_model(layers)
        layers, report = compress_model(layers.eval())
        self.assertEqual(report["packed_layers"], 0)
        self.assertEqual(len(report["skipped"]), 5)
        layer, report = compress_model(self.linear())
        self.assertEqual(report["packed_layers"], 1)
        with torch.enable_grad(), self.assertRaises(RuntimeError):
            layer(torch.zeros(65, dtype=torch.bfloat16))

    def test_explicit_cpu_decoder(self):
        import os
        from mix05_torch import _unpack
        if not os.environ.get("MIX05_LINEAR_LIB"):
            self.skipTest("set MIX05_LINEAR_LIB to test the optional C++ path")
        for width in (63, 64, 65):
            layer = self.linear(width, 65, False)
            words = layer.weight.detach().view(torch.int16)
            words.fill_(0x3f80)
            words[0, 0] = 1
            words[-1, -1] = -1
            packed, report = compress_model(layer)
            self.assertEqual(report["decoder"], "cpp")
            self.assertEqual(report["packed_layers"], 1)
            native = packed.unpack_weight().view(torch.int16)
            self.assertTrue(torch.equal(native, _unpack(packed.packed_weight, words.shape)))
            self.assertTrue(torch.equal(native, words))
            # The last five bytes are an exception record for the last word.
            packed.packed_weight[-5:-1].fill_(255)
            with self.assertRaises(ValueError):
                packed.unpack_weight()

    def test_reject_relative_library_before_modifying_model(self):
        from unittest.mock import patch
        model = torch.nn.Sequential(self.linear()).eval()
        original = model[0]
        with patch.dict("os.environ", {"MIX05_LINEAR_LIB": "relative.so"}):
            with self.assertRaises(ValueError):
                compress_model(model)
        self.assertIs(model[0], original)
