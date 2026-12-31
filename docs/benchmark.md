# Reproduction protocol

Run from the root of the checkout on an idle Apple Silicon Mac with power connected. Close memory-heavy applications first. One benchmark can take several minutes. Only one model runs at a time.

```sh
./setup.sh
./mix05 fetch
./mix05 pack
./mix05 verify
./mix05 pack-reference
./mix05 verify --format q12
./mix05 benchmark --out runs/first
./mix05 report runs/first
```

A completed folder is reused and its results are checked. Pick a fresh output directory for an independent replication. Only resume after an interruption on the same machine with unchanged inputs and binaries. To interrupt, press Control-C. A file named `STOP` in the results directory also stops the launcher before the next process.

## Comparison formats

The primary baseline runs the original BF16 weights on the same Metal computation graph as MIX05. A third implementation helps measure the cost of decoding more compact weights. It stores a 12-bit code for each matrix value and keeps a separate list of exceptions to recover the exact BF16 bits. Including metadata, this format averages 12.027 bits per unique weight. The benchmark logs identify it as `q12`. Reproducing the full comparison requires about 22 GB of free disk space.

| Format | Median peak physical memory | Median peak RSS | Median decode rate |
| --- | ---: | ---: | ---: |
| Original BF16 | 6.245 GB | 6.199 GB | 9.64 tokens/s |
| MIX05 | 4.057 GB | 4.015 GB | 7.05 tokens/s |
| 12-bit codes with exceptions | 4.715 GB | 4.672 GB | 10.16 tokens/s |

## Inputs and measurement boundaries

The three modes run in all six permutations. Each set has one raw BF16 process, one process using the secondary format and one MIX05 process. The launcher leaves three seconds between launches. Each builds a new model context on the GPU. The two prompts are fixed in [plan.json](../plan.json), with 17 and 23 prompt tokens. Sampling is greedy, batch size one. The two requests use 128 and 74 generated tokens, respectively.

* Each process advances through 240 positions with all 151,936 FP32 vocabulary scores retained for comparison per position. SHA-256 and a streaming file comparison against process one guard the 145,858,560-byte logit outputs. All 202 generated token IDs must agree with the recorded baseline. The first 17 output IDs per request also match a separate CPU reference.
* Decode throughput divides 200 steps by total timed step duration. Each timed call includes the GPU work, synchronization, copying logits to host memory and greedy token selection. File writes and hashing of logits are outside each step timer. The fixed prompt IDs avoid tokenization in the timed path. The sum of both first-token latencies and load time including weight hashing are separate metrics.
* Each process uses anonymous pages and shared Metal buffers. Task physical footprint uses the maximum reported macOS ledger peak. Peak resident set size uses `ru_maxrss`. The two counters are reported separately. Neither counter is added to the GPU allocation. The KV cache and working buffers for the benchmark context are part of the measured process. The benchmark reserves 151 token slots per process. Interactive chat uses 512 slots. Single-prompt chat reserves the prompt and requested answer length up to 512 slots. Both can have a different memory peak.
* Immediately before generation and after each request, `mincore` must report every model page resident. These three snapshots cannot independently prove uninterrupted residency between checks. Failures are retained in the rejection log. A retry is allowed only for a residency failure. Slow successful trials stay in the data.

## Interpreting the numbers

For each metric, take the median across six accepted processes per format. Physical savings equal one minus the MIX05 median peak divided by the raw median peak. Apply the same rule to RSS. Speed change is the ratio of the two median throughputs minus one. The paired comparisons in the report are separate.

A stricter project target also requires both memory savings strictly above 35%, median throughput of at least 17.538672429699194 tokens/s, and no loss to either control in any paired round. The report shows its outcome separately. All decisions use unrounded numbers.

The uncompressed and secondary formats use this project's own Metal code with the same 32 ordered FP32 accumulation chains and graph. The comparisons concern this baseline on this hardware. They establish no advantage over MLX, llama.cpp or another implementation.

## Evidence

[Saved measurements](../benchmarks/m4) include the protocol, accepted process logs, six paired comparisons, summary and the two restoration records. For the published series no launches failed residency checks. A separate raw calibration generated the reference token IDs and logit digest. A separate CPU implementation checked the first 17 token IDs for each input. Neither calibration counts toward the 18 timed processes.

Run `python3 report.py` to check the logs with the standard library. The checker recomputes rates and medians and checks the recorded hashes, prompts and token IDs. It cannot regenerate full logit streams from a report. A fresh benchmark regenerates and compares those bytes. Raw logits, weights and compiled binaries stay out of the repository.

Before publication we verified all process IDs were distinct, replaced them with run numbers, omitted the device's recommended working-set size, and recalculated the public log digests. The measured timings, peaks and model outputs are unchanged. The published test uses two English prompts. Its 35% physical savings result was reproducible in all six pairings. Speed varied over time. The data cannot establish the reason for the variation.

## Separate chat tests

With all three formats present, run the following commands. Each accepts a new log filename.

```sh
.venv/bin/python -B check_chat.py chat.jsonl
.venv/bin/python -B check_chat.py --interactive interactive.jsonl
```

Each test repeats one prompt across three cyclic orders. Each format runs once in each position. The input is `Write a short story about a cat who wants to fly to the moon.` with a 74-token cap. The pinned tokenizer encodes 23 input tokens. After the first generated token, 73 timed steps include detokenization and writing output to a pipe. The script compares the exact output text with the reference token IDs decoded by the original tokenizer. The main 18-process benchmark is the test that compares all FP32 logits.

One-shot chat uses a short-lived tokenizer process that exits before loading the model. The main process uses a temporary byte table for streaming responses. It reserves 97 context slots for this prompt. Interactive chat keeps the tokenizer in memory and reserves 512 slots. In the interactive check, one question and a blank line are piped to a fresh session. The comparison includes both terminal prompts. Later turns would reuse the loaded model.

Memory figures cover the main inference process, excluding the external test harness and earlier helper. Whole-command time includes startup, input preparation, weight verification, prefill, generation and shutdown. It excludes the three-second pauses between commands. Decode timing differs from the main benchmark.

### Chat results on Apple M4

[All nine single-prompt runs](../benchmarks/m4/chat.jsonl) produced identical output and passed both residency checks. Medians include three fresh processes per format.

| Format | Peak physical memory | Decode rate | Whole command |
| --- | ---: | ---: | ---: |
| Original BF16 | 6.247 GB | 8.36 tokens/s | 18.60 s |
| MIX05 | 4.058 GB | 6.15 tokens/s | 17.93 s |
| 12-bit codes with exceptions | 4.716 GB | 8.37 tokens/s | 14.90 s |

The compressed model decoded more slowly. Its shorter median time for the complete command includes the cost of loading and checking the weights at every launch. This result cannot predict throughput in a long session.

All nine interactive sessions returned the same output. In round two, the original BF16 process failed the initial weight residency check. We excluded the entire interactive series from performance comparisons and retained [all nine records](../benchmarks/m4/interactive-excluded.jsonl) for inspection.
