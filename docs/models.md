# Which path fits my model?

A safetensors file describes tensors. It does not specify how to execute an arbitrary model. Pick the interface that matches what you have.

| Starting point | Entry point | What it does | What to measure |
| --- | --- | --- | --- |
| Original Qwen2.5-3B-Instruct at the pinned revision | [MIX05 Metal engine](../README.md#quickstart) | Runs greedy decoding directly from packed weights on Apple Silicon | Peak physical memory, peak RSS, tokens/s and exact logits |
| A local directory with Transformers causal LM weights | [try_model.py](torch.md#compare-a-local-causal-language-model) | Loads the checkpoint on CPU and checks the PyTorch adapter against its own raw baseline | Tensor storage and next-token logit bytes |
| An already-loaded PyTorch model | [compress_model](torch.md) | Replaces eligible BF16 linear layers for eager inference | Registered storage, temporary unpacking and the cost of each forward pass |
| A compatible BF16 weight matrix on Apple Silicon | [PackedMatrix](matrix.md) | Reconstructs weights inside the Metal matrix-vector operation | Complete packet size and FP32 output bytes |
| One safetensors file or a directory of shards | [portable.py](portable.md) | Encodes the files for storage, with exact restoration before loading | Total archive bytes and the restored files |

## Measurements beyond the pinned Metal graph

The portable file path restored both of these original checkpoints byte for byte. These are storage results. Compression depends on the weight distribution. Other tensors are preserved even when they are not BF16.

| Checkpoint | Original bytes | Archive bytes | File savings |
| --- | ---: | ---: | ---: |
| SmolLM2-135M | 269,060,552 | 179,298,445 | 33.36% |
| Qwen3-0.6B | 1,503,300,328 | 1,000,224,360 | 33.46% |

The PyTorch adapter packed 210 linear layers in SmolLM2-135M and left the shared output layer in place. Registered tensor storage fell from 269,030,272 to 216,026,162 bytes, a **19.70%** reduction. For four greedy steps all 393,216 bytes of next-token logits matched. The CPU test recomputes each prefix. It measures tensor storage and elapsed time. Peak RAM was outside its scope.

| SmolLM2 CPU decoder | Original BF16 | Packed layers | Difference in elapsed time |
| --- | ---: | ---: | ---: |
| NumPy | 0.143 s | 0.553 s | +287% |
| [Native C++](torch.md) | 0.191 s | 0.231 s | +21% |

Each row shows medians of three timed passes after warm-up, with a separate baseline in each session. The native decoder reduced the time spent on packed inference, though the uncompressed model was faster in both sessions.

## Muse Glimmer

The [original BF16 model](https://huggingface.co/meta-models/Muse-Glimmer-30B) and [1.5 BF16 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) were sampled at the matrix level. Each test uses twelve 128 × 6,656 BF16 slices and counts the entire direct8 packet for each slice. The direct8 decoder reconstructs every bit before the samples are accepted.

| Checkpoint | Sample bytes | Packet bytes | Weight savings on these slices |
| --- | ---: | ---: | ---: |
| Muse-Glimmer-30B | 20,447,232 | 13,644,480 | 33.27% |
| Muse-Glimmer-1.5-30B | 20,447,232 | 13,656,196 | 33.21% |

On Apple M4, we multiplied each slice by four seeded vectors. The packed and original BF16 Metal kernels produced bit-identical FP32 outputs for all 6,144 values per model.

Each [manifest](../benchmarks/muse) identifies the model revision, shard, tensor, starting row, file offset and digest. In each shard we sorted eligible matrices by file offset and took the middle 128 rows of selected matrices. Selection used one midpoint per shard for 1.5 and ten equally spaced midpoint ranks in the first shard plus two in the second for the original version. Only matrices 6,656 columns wide were eligible. No weights are distributed.

Reproduce from local original files with NumPy. Add `--metal` on a supported Mac to compare four seeded vectors per slice against the raw4 kernel.

```sh
python3 probe_muse.py Muse-Glimmer-30B path/to/original
python3 probe_muse.py Muse-Glimmer-1.5-30B path/to/revision --metal
```

These samples test the matrix primitive. They cannot establish a full-model memory reduction, text generation speed or support for the complete multimodal architecture. The Qwen Metal engine will reject a Muse checkpoint.

## Common limits

- Quantized GGUF, GPTQ and FP4 models cannot be used as original BF16 data. A portable archive preserves an existing safetensors file in its current dtype.
- The portable archive and the PyTorch adapter use their own formats. Neither is an input to the Qwen engine.
- Check stored weights, peak process memory and generation throughput separately. A smaller package may require temporary buffers or slow a forward pass.
- A model can reproduce its original logits exactly and still give a wrong answer.
