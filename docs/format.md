# What MIX05 stores

This is a fixed recipe for a single revision of [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). The manifest selects an encoding for each tensor and lists the byte count and hash used for testing. The encoder reads the original BF16 data. The decoder does not need the recipe, training data, the original checkpoint, or another model.

The 229,376-byte header starts with the eight ASCII bytes `M4MIX005` and a little-endian 64-bit JSON region length. The space-padded JSON stores the original shard headers in Base64 and the tensor directory. Tensor offsets start immediately after this header. Packets are padded to eight bytes. All sizes below count those bytes.

| Mode | Tensors | Stored bytes | Decoder |
| --- | ---: | ---: | --- |
| 0 | 181 | 483,328 | Original BF16 vectors |
| 4 | 1 | 698,888 | Direct byte label plus suffix |
| 7 | 1 | 30,133,440 | Joint code for pairs of weights |
| 8 and 9 | 233 | 3,496,760,848 | Eight conditional codebooks with a separate embedding alias map in mode 9 |
| 10 and 11 | 18 | 456,347,968 | Rank-64 prediction plus exact corrections and direct fallback rows |
| Header | | 229,376 | Directory and original safetensors headers |
| **Total** | **434** | **3,984,653,848** | |

## Exact reconstruction

* Direct blocks store a sign and a seven-bit label per weight. The label selects a base value and a suffix length. The suffix restores the remaining bits. In phase blocks the row and column scales select one of eight tables. Absolute addresses are shared across short row groups.
* The embedding has 2,152 repeated rows. The bit mask, prefix ranks and row references restore their original positions. Matching a hash alone is insufficient. The encoder compares row contents too.
* In 18 early MLP matrices, selected low-amplitude rows are predicted by two integer factors with 64 terms. The predictor is approximate. A four-bit tag and a variable-length correction restore every BF16 word, including its sign. Other rows use direct codes. The gate/up kernels evaluate groups of eight output rows. The down kernel interleaves correction streams for 16 outputs while preserving all 32 input accumulation chains. Potential rounding-boundary cases use shorter partial sums.
* The paired format stores a rectangle index and exact offsets within the rectangle. Its decoding table is in the packet.

Every table, factor, exception, alias and alignment byte is included. The two original files total 6,171,926,992 bytes. The archive uses 35.35% fewer bytes than the deduplicated payload. The bits-per-weight calculation uses **6,163,062,784 bytes** of deduplicated BF16 payload as the denominator, excluding original file headers. That counts 3,081,531,392 positions. Equal scalars at unrelated positions count separately.

## Scope of the implementation

The independent restoration path is [codec/decode.py](../codec/decode.py). The GPU implementation is [engine/whole.metal](../engine/whole.metal). Prediction is reconstructed in the matrix-vector operation. Weights stay in shared memory and the implementation never materializes a full BF16 copy for generation. The original BF16 and the [secondary benchmark format](benchmark.md#comparison-formats) use a separate host and kernels under [engine/control](../engine/control).

The encoder fits its factors locally. Its randomized subspace iteration has a fixed seed. Changes in NumPy, BLAS, system math or CPU architecture can change the predictor and therefore the archive hash. The current tool stops if that happens. Do not remove the hash checks or pass untrusted packets into the native code.
