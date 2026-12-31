# A reusable BF16 matrix on Metal

Use a unified-memory Mac with 32-lane Metal SIMD groups, the Xcode command line tools and NumPy. Run from the repository root. Construction compiles the native bridge and the existing Metal kernels on first use, then uploads one matrix. Reuse that object for subsequent vectors.

```python
import numpy as np
from mix05_metal import PackedMatrix

rng = np.random.default_rng(42)
samples = rng.standard_normal((128, 6656)).astype(np.float32)
words = (samples.view(np.uint32) >> 16).astype(np.uint16)
x = rng.standard_normal(6656).astype(np.float32)

with PackedMatrix(words) as compressed, PackedMatrix(words, packed=False) as raw:
    y = compressed.matvec(x)
    assert y.tobytes() == raw.matvec(x).tobytes()
    print(compressed.shape, compressed.nbytes, raw.nbytes)
```

The example truncates random FP32 values to create BF16 test inputs. For existing weights pass their original 16-bit words directly. The constructor accepts a finite two-dimensional NumPy uint16 matrix with at least one row. Width must be a positive multiple of 256 up to 65,536. The matrix must fit both the device buffer limit and the 2²⁸-word implementation limit.

The default path generates a BF8DIR07 block, decodes it independently on CPU and checks every word before upload. External packets are unsupported. The direct8 kernel reconstructs weights during multiplication. The raw4 reference uses the same FP32 fused operations and reduction order. Other matrix libraries may round differently.

Each synchronous `matvec(x)` accepts one finite FP32 NumPy vector of length equal to the column count and returns a fresh FP32 vector with one element per row. The context manager releases per-matrix buffers on exit. Alternatively, call `close()` explicitly. The source array can be discarded after construction.

`nbytes` is the stored weight buffer length, including packet overhead. It excludes compilation, temporary CPU copies, allocator overhead and input/output buffers. Small matrices can grow. This API covers one matrix-vector operation and makes no end-to-end inference or speed claim.

Run the optional hardware parity test with

```sh
MIX05_TEST_METAL=1 python3 -m unittest discover -s tests -p test_matrix.py -v
```
