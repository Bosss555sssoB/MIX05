![MIX05 — Lossless BF16 inference with Metal, PyTorch and safetensors](docs/mix05.svg)

# MIX05 · Keep every BF16 bit

**Can you fit a 3B model into about 4 GB of working memory without rounding away a single weight?**

**6.245 GB → 4.057 GB** peak physical memory on Apple M4. All 202 generated tokens matched in 18 runs. Decode speed was 26.85% lower than our raw BF16 control.

MIX05 runs Qwen2.5-3B-Instruct from a packed checkpoint on Apple Silicon. Metal kernels read compressed weights and reconstruct them during matrix-vector multiplication. You can also reverse the entire archive and compare both original safetensors files byte for byte.

[Try it locally](#try-it-without-downloading-a-model) · [Run the Metal demo](#run-the-metal-demo) · [Bring your own model](#bring-your-own-model) · [Inspect the results](#measured-on-apple-m4) · [How it works](docs/format.md)

## Try it without downloading a model

```sh
git clone https://github.com/Bosss555sssoB/MIX05.git
cd MIX05
python3 report.py
```

The report uses only the Python standard library. It recalculates the benchmark from the included measurements. To test the portable codec on a synthetic matrix with over a million BF16 values, install NumPy in your Python environment.

```sh
python3 -m pip install numpy
python3 quickcheck.py
```

The demo compares every restored byte, including signed zero and a NaN payload. No API key, GPU or model account is required.

## Bring your own model

| I want to… | Start here | Scope |
| --- | --- | --- |
| Compress and recover model files | [Portable archive](docs/portable.md) | Individual safetensors files or a directory of shards. Restore before loading. |
| Try an existing model in Python | [PyTorch adapter](docs/torch.md) | Eligible dense BF16 linear layers. Temporary decoding may slow inference. |
| Use a packed matrix in a custom runtime | [Metal matrix API](docs/matrix.md) | Finite BF16 matrices of supported shapes, compared with a raw Metal kernel. |
| Generate text from a compressed checkpoint | [MIX05 demo](#run-the-metal-demo) | One pinned Qwen2.5-3B-Instruct release on Apple Silicon. |

```sh
python3 portable.py pack model.safetensors weights.stbf
python3 portable.py verify weights.stbf
python3 portable.py restore weights.stbf recovered.safetensors
```

Already have a BF16 model in PyTorch? Use a fresh copy for inference. Conversion replaces eligible layers in place.

```python
import torch
from mix05_torch import compress_model

model, report = compress_model(model.eval())
print(report["packed_layers"], "layers packed")
print(report["saved_bytes"], "bytes saved on eligible weights")

with torch.inference_mode():
    output = model(**inputs)
```

For a local Transformers causal LM, [compare the logits](docs/torch.md#compare-a-local-causal-language-model) with `python3 try_model.py path/to/model`. See [results on SmolLM2, Qwen3 and Muse Glimmer samples](docs/models.md). Each interface has its own measurement. The full-model Metal result applies only to the pinned Qwen checkpoint.

## Measured on Apple M4

**2.19 GB less peak physical memory. Every tested logit matched.** On this run MIX05 traded speed for memory. Median decode throughput fell 26.85% relative to our own BF16 engine.

![Physical memory and decoding speed across six runs per format](docs/m4.svg)

| Qwen2.5-3B-Instruct | Peak physical memory | Peak RSS | Decode speed |
| --- | ---: | ---: | ---: |
| Raw BF16 | 6.245 GB | 6.199 GB | 9.64 tokens/s |
| **MIX05** | **4.057 GB** | **4.015 GB** | 7.05 tokens/s |
| G12 speed control | 4.715 GB | 4.672 GB | **10.16 tokens/s** |

The median physical peak fell **35.04%**. Each of six pairings saved over 35%, with a narrow margin. MIX05 beat BF16 on speed in one of six rounds. G12 was faster in all six. Rates varied over the session. These are medians from one device, two short prompts and three implementations in this repository. Longer contexts and other machines may give different results.

**How we checked.** All 18 processes produced the same 202 token IDs and the same 36,464,640 FP32 logit values per run. Both original weight files were restored and compared byte for byte. The benchmark includes all six possible run orders.

[Inspect the six rounds](benchmarks/m4/rounds.csv) · [Read the protocol](docs/benchmark.md) · [Reproduce the measurements](docs/benchmark.md#reproduction-protocol)

## Run the Metal demo

You need a native Apple Silicon terminal, Python 3.12, Xcode Command Line Tools and a writable APFS folder. Allow about 16 GB of free storage for setup, source weights, compressed weights and verification, or 22 GB with the G12 control. The tested chip family is Apple M4. Other hardware is unverified.

Review the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) before downloading the weights. This checkpoint is intended for non-commercial research and evaluation under those terms.

```sh
./setup.sh
./mix05 demo "Why is the sky blue?"
```

You can also open **Start.command** in Finder. It asks before downloading weights. If an archive extractor dropped executable permissions, run `chmod +x setup.sh mix05 Start.command` in the extracted folder. Install the command line tools with `xcode-select --install` if needed. If Python 3.12 is outside your search path, set `PYTHON` to its executable before setup.

The first run downloads about 6.18 GB from a pinned model revision, builds a 3.985 GB archive and restores each original shard for a SHA-256 and byte-for-byte comparison. A partial pack resumes at validated tensor boundaries. After setup, you can chat offline.

```sh
./mix05 chat "Explain lossless compression in one sentence." --stats
./mix05 chat
```

One question on the command line uses a smaller context allocation. Interactive mode keeps the tokenizer loaded and reserves 512 slots. Each question starts a new context. The prompt, chat template and answer must fit within 512 tokens. Use `--tokens 64` after a question to limit the reply. A bit-exact model can still produce incorrect answers.

<details>
<summary><strong>Use existing Qwen weights, verify a pack or restore the original files</strong></summary>

Supply both original shards, `config.json` and `tokenizer.json` from the [pinned revision](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). The directory needs to be writable. Only `fetch` and `demo` download model files.

```sh
./mix05 --model-dir path/to/qwen pack
./mix05 --model-dir path/to/qwen verify
./mix05 --model-dir path/to/qwen chat "Hello"
./mix05 --model-dir path/to/qwen restore ./restored
```

Restore needs only `mix05.bfl` and writes to a new directory. For diagnostics use `./mix05 doctor`. A digest mismatch can indicate an incorrect model revision or a difference in the encoding environment. Keep the checks enabled.

</details>

## What is inside a packed weight?

A BF16 value has one sign bit, eight exponent bits and seven fraction bits. In this checkpoint, some patterns occur far more often than others. MIX05 gives those patterns shorter descriptions. The remaining bits, exceptions and any predictor corrections travel with the weights. A separate decoder reconstructs the original 16-bit words.

Across 434 tensors, the archive stores **3,984,653,848 bytes**, including metadata. That is **10.345 bits per unique weight position**. The denominator counts 2,152 repeated embedding rows only once. The archive is 35.346% smaller than the deduplicated BF16 payload. [Explore the packet layout and decoder](docs/format.md).

## Help test MIX05

If you find this useful, **star the repository**. The most helpful contribution is a comparison on another machine or checkpoint. Include the baseline, exactness check and all timings, even if the result is slower. [Read the testing guide](CONTRIBUTING.md) and [share a result](https://github.com/Bosss555sssoB/MIX05/issues).

## License

The code is licensed under [Apache-2.0](LICENSE). No model weights or tokenizer files are included. Qwen weights are obtained separately and remain subject to the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE). For other checkpoints, follow the corresponding model terms. See [NOTICE](NOTICE).
