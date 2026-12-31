# Test a model or contribute a change

The most useful result is a reproducible one. A report that shows a slowdown or no savings is welcome.

## What to report

- Which path you ran. Choose Metal inference, a Metal matrix, a PyTorch model or a portable archive.
- A public model ID and revision, if shareable. For private data, use a synthetic example instead.
- Weight dtype, device family, context length, batch size and the number of repetitions.
- What you compared. State whether you measured file bytes, packed weights, all tensor storage, peak resident memory or physical footprint. Keep those numbers separate.
- A baseline, every measured trial and your exactness test. For a speed comparison, use the same prompts, stop conditions, hardware and output checks in both runs.

## What to leave out

Do not upload models, private prompts, generated private text, environment dumps, tokens, usernames, machine names, local paths or unreviewed logs. Redact identifying details in error messages and screenshots. Review your public Git author name and email before sending a patch.

## Development

Use small synthetic fixtures in tests. An offline reader should be able to run `python3 report.py` without any model or accelerator. On a supported Mac, run `./setup.sh` and `./mix05 report`. In an environment with PyTorch and NumPy, run `python3 -m unittest discover -s tests -p test_torch_adapter.py`.

Preserve the original benchmark evidence when experimenting. Write a new results directory for each independent run. Include the encoded metadata, exceptions and any per-model side tables in weight sizes. For any proposed codec, recovery of the original BF16 bits is the first acceptance test.
