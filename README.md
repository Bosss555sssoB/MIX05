![MIX05 — Lossless BF16 inference with Metal, PyTorch and safetensors](docs/mix05.svg)

# Lossless BF16 inference on Apple Silicon

MIX05 runs **Qwen2.5-3B-Instruct** directly from compressed weights. Its Metal kernels reconstruct the original BF16 values as they multiply, so the model can generate text without unpacking the full checkpoint into memory.

On an Apple M4, MIX05 reduced median peak memory from **6.25 GB to 4.06 GB**. The restored weights and all tested outputs matched bit for bit. The trade-off was slower decoding, from **9.64 to 7.05 tokens per second**.

[Quickstart](#quickstart) · [Benchmark](#benchmark) · [Other models](#other-models) · [Format specification](docs/format.md) · [Apache 2.0](LICENSE)

## Quickstart

The Metal demo requires an Apple Silicon Mac, native Python 3.12, Xcode Command Line Tools and about 16 GB of free disk space on APFS. Review the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) before downloading the model.

```sh
git clone https://github.com/Bosss555sssoB/MIX05.git
cd MIX05
./setup.sh
./mix05 demo "Why is the sky blue?"
```

The first run downloads 6.18 GB of model files, builds a 3.985 GB archive and checks both restored weight files byte for byte. Subsequent sessions run offline.

```sh
./mix05 chat "Explain lossless compression in one sentence." --stats
./mix05 chat
```

<details>
<summary>Installation, local weights and recovery</summary>

You can also open **Start.command** in Finder. It asks before downloading the model. If a ZIP extractor removed executable permissions, run `chmod +x setup.sh mix05 Start.command`. Install the command line tools with `xcode-select --install`. If Python 3.12 is outside your search path, set `PYTHON` to its executable before setup.

To use an existing checkpoint, place both original shards, `config.json` and `tokenizer.json` from the [supported revision](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) in a writable directory.

```sh
./mix05 --model-dir path/to/qwen pack
./mix05 --model-dir path/to/qwen verify
./mix05 --model-dir path/to/qwen chat "Hello"
./mix05 --model-dir path/to/qwen restore ./restored
```

Packing can resume at verified tensor boundaries. Restoration only requires `mix05.bfl` and writes the original shards to a new directory. Use `./mix05 doctor` for diagnostics.

Each question starts a fresh context. The prompt, chat template and answer must fit within 512 tokens. Append `--tokens 64` to a command to limit the reply to 64 tokens.

</details>

## Benchmark

![Qwen2.5-3B-Instruct on Apple M4. Peak physical memory fell 35.04% and decode throughput fell 26.85%.](docs/m4.svg)

The chart compares MIX05 with the same model running on this project's uncompressed BF16 Metal engine. Across six paired runs, peak physical memory fell by **2.19 GB** at the median. MIX05 decoded faster in one of the six pairs. These measurements cover two short prompts on one Mac.

All **202 generated token IDs and 36,464,640 FP32 logits** matched bit for bit in every run. You can audit the recorded results with the Python standard library, without downloading a model.

```sh
python3 report.py
```

[Measurement protocol](docs/benchmark.md) · [All six rounds](benchmarks/m4/rounds.csv) · [Raw measurements](benchmarks/m4)

## Other models

The full Metal text generator currently supports the pinned Qwen checkpoint. The following tools work independently of that model.

| Task | Interface | Scope |
| --- | --- | --- |
| Compress and restore a checkpoint | [Portable archive](docs/portable.md) | Single or sharded safetensors files |
| Run a local model in PyTorch | [PyTorch adapter](docs/torch.md) | Eligible BF16 linear layers |
| Multiply a compressed matrix on the GPU | [Metal API](docs/matrix.md) | Supported BF16 matrix shapes |

For example, to archive a local safetensors file with Python and NumPy, run

```sh
python3 portable.py pack model.safetensors weights.stbf
python3 portable.py verify weights.stbf
python3 portable.py restore weights.stbf recovered.safetensors
```

See [results for SmolLM2, Qwen3 and Muse Glimmer](docs/models.md) for the distinction between file size, tensor storage and inference memory.

## How it works

BF16 weights often share exponent patterns. MIX05 assigns shorter codes to common patterns and stores enough information to recover every exception. Some matrices use a predictor with exact corrections. The embedding table stores repeated rows once.

The archive uses **10.345 bits per weight** across 434 tensors, including indexes, tables and padding. This count excludes 2,152 duplicate embedding rows. [Read the format specification](docs/format.md).

## Contributing

[Share a benchmark](CONTRIBUTING.md) on another Mac or checkpoint. Include the baseline, all timings and how you verified the output. If MIX05 is useful to you, consider starring the repository.

## License

MIX05 is licensed under [Apache 2.0](LICENSE). Model weights and tokenizer files are distributed separately under their own terms. See [NOTICE](NOTICE).
