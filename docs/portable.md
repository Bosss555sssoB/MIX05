# Portable safetensors storage

Use Python 3.10+ and NumPy. This CPU tool works offline and needs no model configuration. It creates a separate storage format. Restore the original files before using them with an inference runtime.

```sh
python3 portable.py pack model.safetensors weights.stbf
python3 portable.py verify weights.stbf
python3 portable.py restore weights.stbf recovered.safetensors

python3 portable.py pack shards/ collection.stbf
python3 portable.py restore collection.stbf recovered/
```

A directory input selects only regular `.safetensors` files directly inside it. Keep index JSON files, tokenizer files and other assets separately. Directory restoration preserves shard names. The destination must be new, with an existing parent directory on a filesystem that supports hard links. Temporary staging requires room for one archive or one full restored copy.

The encoder separates each BF16 word into an exponent byte and a sign-plus-fraction byte. It uses Huffman-only DEFLATE on the exponent stream. Other bytes, including the original header, use ordinary DEFLATE. Blocks stay raw when compression would expand them. No floating-point conversion takes place. Headers over 8 MiB bypass tensor discovery and use the generic byte path.

Each command prints JSON with byte counts and the SHA-256 of the entire archive. Verify and restore check each recovered file's SHA-256 and the archive trailer before publishing any output. Verify discards recovered bytes. Checksums detect corruption. For untrusted inputs, compare the archive digest to an independently trusted value and set `--max-bytes N` on verify or restore to limit total decoded output. The default ceiling is 1 TiB across at most 16,384 files. Each block decodes to at most 2 MiB. The tool preserves file contents without validating model semantics or preserving filesystem metadata.

Run the CPU-only tests with `python3 -m unittest discover -s tests -p test_portable.py`.
