"""Optional, model-independent PyTorch BF16 adapter for eager inference.

Call model, report = compress_model(model.eval()) after loading weights.
This module needs only NumPy and PyTorch. It does not use a Metal kernel.
"""

from collections import Counter
import ctypes
from functools import lru_cache
import os
import struct
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_HEADER = struct.Struct("<4sIIB3x")  # magic, rows, columns, first exponent
_PATCH = np.dtype([("index", "<u4"), ("exponent", "u1")])
_CHUNK = 1 << 19  # even, bounds temporary work arrays


def _pack(weight):
    """Return one owning CPU byte tensor, or None if the packet would grow."""
    rows, cols = weight.shape
    n = weight.numel()
    end = _HEADER.size + n + (n + 1) // 2
    if end >= 2 * n:
        return None
    # Transfer integer bit patterns so NaN payloads and signed zeros survive.
    words = weight.detach().view(torch.int16).cpu().numpy().reshape(-1).view(np.uint16)
    counts = np.zeros(256, dtype=np.int64)
    for start in range(0, n, _CHUNK):
        w = words[start:start + _CHUNK]
        counts += np.bincount((w >> 7) & 255, minlength=256)
    windows = np.convolve(counts, np.ones(16, dtype=np.int64), mode="valid")
    base = int(windows.argmax())
    exceptions = n - int(windows[base])
    size = end + exceptions * _PATCH.itemsize
    if size >= 2 * n:
        return None

    packet = torch.empty(size, dtype=torch.uint8, device="cpu")
    buf = packet.numpy()
    _HEADER.pack_into(buf, 0, b"BL12", rows, cols, base)
    low = buf[_HEADER.size:_HEADER.size + n]
    pairs = buf[_HEADER.size + n:end]
    patches = buf[end:].view(_PATCH)
    cursor = 0
    for start in range(0, n, _CHUNK):
        w = words[start:start + _CHUNK]
        low[start:start + w.size] = (w & 127) | ((w >> 8) & 128)
        exp = ((w >> 7) & 255).astype(np.uint8)
        code = exp - np.uint8(base)
        bad = np.flatnonzero(code > 15)
        dest = patches[cursor:cursor + bad.size]
        dest["index"] = start + bad
        dest["exponent"] = exp[bad]
        cursor += bad.size
        code[bad] = 0
        # The last odd element occupies the low nibble of its own byte.
        p = pairs[start // 2:(start + w.size + 1) // 2]
        p[:] = code[::2]
        p[:w.size // 2] |= code[1::2] << 4
    if cursor != exceptions:
        raise RuntimeError("exponent count mismatch")
    return packet


@lru_cache(maxsize=1)
def _load_decoder(path):
    """Load only the explicitly selected local library. Never invoke a compiler."""
    if not os.path.isabs(path):
        raise ValueError("MIX05_LINEAR_LIB must be an absolute path to a trusted library.")
    decoder = ctypes.CDLL(path).mix05_unpack_bl12
    decoder.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    decoder.restype = ctypes.c_int
    return decoder


def _unpack(packet, shape, decoder=None):
    if packet.device.type != "cpu" or packet.dtype != torch.uint8:
        raise RuntimeError("Move the model before compression. Packed buffers must stay on CPU.")
    if packet.ndim != 1 or not packet.is_contiguous() or packet.numel() < _HEADER.size:
        raise ValueError("invalid packed linear buffer")
    buf = packet.numpy()
    magic, rows, cols, base = _HEADER.unpack_from(buf)
    n = rows * cols
    end = _HEADER.size + n + (n + 1) // 2
    if (magic != b"BL12" or (rows, cols) != shape or base > 240
            or end > buf.size or (buf.size - end) % _PATCH.itemsize):
        raise ValueError("invalid packed linear weight")
    out = torch.empty(shape, dtype=torch.int16, device="cpu")
    if decoder is not None:
        status = decoder(packet.data_ptr(), packet.numel(), out.data_ptr(), n)
        if status:
            raise ValueError(f"invalid packed linear weight (BL12 status {status})")
        return out
    low = buf[_HEADER.size:_HEADER.size + n]
    pairs = buf[_HEADER.size + n:end]
    words = out.numpy().reshape(-1).view(np.uint16)
    for start in range(0, n, _CHUNK):
        part = words[start:start + _CHUNK]
        part[:] = low[start:start + part.size]
        part[:] = (part & 127) | ((part & 128) << 8)
        p = pairs[start // 2:(start + part.size + 1) // 2].astype(np.uint16)
        part[::2] |= ((p & 15) + base) << 7
        part[1::2] |= ((p[:part.size // 2] >> 4) + base) << 7
    patches = buf[end:].view(_PATCH)
    for start in range(0, len(patches), _CHUNK):
        p = patches[start:start + _CHUNK]
        index = p["index"]
        words[index] = (words[index] & 0x807f) | (p["exponent"].astype(np.uint16) << 7)
    return out


class PackedLinear(nn.Module):
    """One packed CPU buffer and the original optional bias. No weight cache."""

    def __init__(self, layer, packet, decoder=None):
        super().__init__()
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self._target = layer.weight.device
        self._decoder = decoder
        self.register_buffer("packed_weight", packet)
        self.register_parameter("bias", layer.bias)
        self.eval()

    def unpack_weight(self):
        """Return a fresh BF16 weight on the original device."""
        raw = _unpack(self.packed_weight, (self.out_features, self.in_features), self._decoder)
        return raw.to(self._target).view(torch.bfloat16)

    def forward(self, input):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("PackedLinear requires eval() and inference_mode() or no_grad().")
        return F.linear(input, self.unpack_weight(), self.bias)


def _storage_key(tensor):
    if tensor is None or tensor.device.type == "meta" or tensor.layout != torch.strided:
        return None
    try:
        return tensor.device, tensor.untyped_storage().data_ptr()
    except (RuntimeError, NotImplementedError):
        return None


def _reason(layer, uses):
    if type(layer) is not nn.Linear:
        return "custom linear"
    if layer.training:
        return "training"
    if ("forward" in vars(layer) or hasattr(layer, "_hf_hook") or layer._modules
            or layer._buffers or set(layer._parameters) - {"weight", "bias"}
            or any(v for k, v in vars(layer).items() if k.endswith("_hooks"))):
        return "customized or hooked"
    w = layer.weight
    if type(w) is not nn.Parameter or w.dtype != torch.bfloat16:
        return "not a plain BF16 parameter"
    if w.device.type not in ("cpu", "cuda", "mps"):
        return "unsupported device"
    if (w.layout != torch.strided or not w.is_contiguous() or w.is_neg()
            or w.shape != (layer.out_features, layer.in_features)
            or not 0 < w.numel() < 2**32):
        return "unsupported weight layout"
    if uses[_storage_key(w)] != 1 or w.untyped_storage().nbytes() != 2 * w.numel():
        return "shared or partial storage"
    b = layer.bias
    if b is not None and (type(b) is not nn.Parameter or b.device != w.device
                          or b.dtype != w.dtype or b.shape != (layer.out_features,)
                          or uses[_storage_key(b)] != 1):
        return "unsupported or shared bias"
    return None


def _scan(model):
    # Traverse all registered paths, including aliases. Keep paths and integer
    # pointers only, so replacing a layer releases its storage immediately.
    uses = Counter()
    paths = []
    for path, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, nn.Linear):
            paths.append(path)
        for group in (module._parameters, module._buffers):
            for value in group.values():
                key = _storage_key(value)
                if key is not None:
                    uses[key] += 1
    return paths, uses


def compress_model(model):
    """Replace profitable plain BF16 Linear children in place and return (root, report).

    Always use the returned root, including when the model itself is Linear.
    Byte totals cover only replaced weights and include every packet byte.
    MIX05_LINEAR_LIB optionally selects a trusted, explicitly built CPU decoder.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("expected torch.nn.Module")
    if model.training:
        raise ValueError("Call model.eval() before compression.")
    if sys.byteorder != "little":
        raise RuntimeError("This adapter requires a little-endian host.")

    path_to_library = os.environ.get("MIX05_LINEAR_LIB")
    decoder = _load_decoder(path_to_library) if path_to_library else None
    paths, uses = _scan(model)
    report = dict(packed_layers=0, original_bytes=0, stored_bytes=0, skipped={},
                  decoder="cpp" if decoder is not None else "numpy")
    for path in paths:
        layer = model.get_submodule(path)
        reason = _reason(layer, uses)
        if not reason:
            packet = _pack(layer.weight)
            if packet is None:
                reason = "no byte savings"
        if reason:
            report["skipped"][path or "<root>"] = reason
            continue
        replacement = PackedLinear(layer, packet, decoder)
        if path:
            parent, _, name = path.rpartition(".")
            setattr(model.get_submodule(parent), name, replacement)
        else:
            model = replacement
        report["packed_layers"] += 1
        report["original_bytes"] += layer.weight.numel() * layer.weight.element_size()
        report["stored_bytes"] += packet.untyped_storage().nbytes()
        del layer
    report["saved_bytes"] = report["original_bytes"] - report["stored_bytes"]
    return model, report
