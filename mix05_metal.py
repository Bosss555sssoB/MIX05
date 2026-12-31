"""One reusable Metal matrix. Only original BF16 words are accepted."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import weakref

import numpy as np

from codec.decode import decode
from codec.direct import encode_g8

_ENGINE = Path(__file__).resolve().parent / "engine"


@lru_cache(maxsize=1)
def _bridge():
    if sys.platform != "darwin":
        raise RuntimeError("The Metal matrix interface requires macOS.")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "matrix.dylib"
        subprocess.run(["clang++", "-O3", "-std=c++17", "-dynamiclib", "-fobjc-arc",
                        "-Wno-deprecated-declarations", "-framework", "Foundation",
                        "-framework", "Metal", str(_ENGINE / "matrix.mm"),
                        "-o", str(binary)], check=True)
        lib = ct.CDLL(str(binary))
    ptr = ct.c_void_p
    lib.matrix_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t, ct.c_uint32,
                                  ct.c_uint32, ct.c_int, ct.POINTER(ptr)]
    lib.matrix_create.restype = ct.c_int
    lib.matrix_mv.argtypes = [ptr, ptr, ptr]
    lib.matrix_mv.restype = ct.c_int
    lib.matrix_error.argtypes = []
    lib.matrix_error.restype = ct.c_char_p
    lib.matrix_free.argtypes = [ptr]
    lib.matrix_free.restype = None
    return lib, (_ENGINE / "whole.metal").read_bytes()


def _prepare(words, packed):
    if not isinstance(packed, bool):
        raise TypeError("packed must be a bool")
    if not isinstance(words, np.ndarray) or words.ndim != 2 or words.dtype != np.uint16:
        raise TypeError("Expected a 2-D uint16 NumPy array of BF16 words")
    h, d = words.shape
    if not h or not 0 < d <= 65536 or d % 256 or h*d > 2**28:
        raise ValueError("Expected nonempty rows, width a multiple of 256 up to 65536, "
                         "and at most 2**28 words")
    w = np.array(words, copy=True, order="C", subok=False)
    for start in range(0, h, 128):
        if np.any((w[start:start+128] & 0x7f80) == 0x7f80):
            raise ValueError("Nonfinite BF16 weights are unsupported")
    if not packed:
        return (h, d), w.tobytes()
    # Extreme finite scales may overflow the statistical predictor, but the
    # modular residual and the full-width escape still preserve their bits.
    with np.errstate(over="ignore", under="ignore"):
        packet = encode_g8(w)
    if not np.array_equal(decode(packet), w):
        raise RuntimeError("Independent CPU reconstruction differs from the BF16 input")
    return (h, d), packet


class PackedMatrix:
    """Synchronous FP32 matrix-vector multiply using direct8 or the raw4 control."""

    def __init__(self, words, *, packed=True):
        self._shape, packet = _prepare(words, packed)
        self._nbytes = len(packet)
        self._lock = threading.Lock()
        lib, source = _bridge()
        self._lib = lib
        self._handle = ct.c_void_p()
        if lib.matrix_create(source, packet, self._nbytes, *self._shape,
                             packed, ct.byref(self._handle)):
            raise RuntimeError(lib.matrix_error().decode(errors="replace"))
        self._dispose = weakref.finalize(self, lib.matrix_free, self._handle)

    @property
    def shape(self):
        return self._shape

    @property
    def nbytes(self):
        """Weight-buffer bytes including format overhead, excluding runtime allocations."""
        return self._nbytes

    def matvec(self, x):
        """Multiply by a finite float32 vector and return a fresh float32 vector."""
        with self._lock:
            if not self._dispose.alive:
                raise RuntimeError("Matrix is closed")
            h, d = self._shape
            if not isinstance(x, np.ndarray) or x.dtype != np.float32:
                raise TypeError("Expected a float32 NumPy vector")
            if x.shape != (d,):
                raise ValueError(f"Expected shape ({d},)")
            x = np.ascontiguousarray(x)
            if not np.isfinite(x).all():
                raise ValueError("Expected finite input")
            y = np.empty(h, dtype=np.float32)
            if self._lib.matrix_mv(self._handle, x.ctypes.data, y.ctypes.data):
                raise RuntimeError(self._lib.matrix_error().decode(errors="replace"))
            return y

    def close(self):
        with self._lock:
            self._dispose()

    def __enter__(self):
        if not self._dispose.alive:
            raise RuntimeError("Matrix is closed")
        return self

    def __exit__(self, *_):
        self.close()
