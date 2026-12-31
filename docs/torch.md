# Pack an existing PyTorch model

This optional adapter works with ordinary BF16 `torch.nn.Linear` layers in an already loaded model. Use an environment with PyTorch 2.x and NumPy. Run from the repository root or put it on your Python import path. The default NumPy decoder needs no compiler. The adapter runs locally and downloads nothing.

```python
import torch
from mix05_torch import compress_model

# Load your model and move it to the desired device first.
model, report = compress_model(model.eval())
print(report["packed_layers"], "layers packed")
print(report["saved_bytes"], "weight bytes saved")
print(report["skipped"])

with torch.inference_mode():
    output = model(**inputs)  # Use your model's usual calling convention.
```

**Keep the returned model.** Conversion replaces eligible children in place. If the root itself is a linear layer, the returned root replaces it. Use a disposable inference instance and keep the original checkpoint on disk. Reload that checkpoint to return to the original architecture.

## What changes

Each packed weight becomes a CPU byte buffer. Every weight retains one sign bit, seven fraction bits and a four-bit exponent offset. A shared 16-value exponent window covers the most frequent contiguous range. Each exception stores its exact exponent and a 32-bit position. A 16-byte header records the dimensions and window. Small or expensive packets are skipped. The bias stays in place. The bit pattern of every weight, including signed zeros and NaN payloads, can be recovered with `layer.unpack_weight()`.

Every call reconstructs that layer's weight on CPU, transfers it to the original device if needed and calls PyTorch's `functional.linear`. The adapter keeps no decoded weight cache. This portable implementation is separate from the MIX05 Metal codec. Its performance and memory savings must be measured independently.

`original_bytes`, `stored_bytes` and `saved_bytes` count only the replaced weight tensors and their complete packet storage. They exclude biases, skipped layers, Python objects, activations, allocator reserves and working memory. Peak memory can rise during conversion and inference. Conversion needs the already loaded model. GPU use can temporarily hold a CPU and a device copy of a decoded weight. Repeated decoding and transfers can slow generation considerably. Asynchronous operations, concurrent forwards and external references can keep additional tensors alive.

## Optional faster CPU decoding

Build the C++17 decoder yourself to unpack directly into a PyTorch CPU tensor. It uses NEON on Apple Silicon and a portable loop on other little-endian CPUs. It changes only the unpacking step. The same packed bytes and PyTorch linear operation are used.

On macOS, run these commands from the repository root in one shell.

```sh
build=$(mktemp -d)
c++ -O3 -std=c++17 -mcpu=native -dynamiclib linear_cpu.cpp -o "$build/linear.dylib"
export MIX05_LINEAR_LIB="$build/linear.dylib"
python3 -m unittest discover -s tests -p test_torch_adapter.py -v
```

On Linux use `c++ -O3 -std=c++17 -fPIC -shared linear_cpu.cpp -o "$build/linear.so"` instead and export the corresponding absolute path. Only select a library you built and trust. Loading a shared library runs native code. Nothing compiles at import or conversion time. An invalid path fails before model conversion.

Now run the example above or, with Transformers installed, run `python3 try_model.py /path/to/local/model`. Check `report["decoder"]` for `"cpp"` or `"numpy"` in your own script. To compare with NumPy, run `unset MIX05_LINEAR_LIB` and start a fresh run from the original weights. Decoder selection happens at conversion time. A faster unpacker may still leave generation slower than raw BF16.

## Compatibility

- Use eager inference with `eval()` and `torch.inference_mode()` or `torch.no_grad()`. Training and autograd are unsupported. Avoid external optimizers or saved state dictionaries that still own the old weights.
- The adapter accepts contiguous, dense BF16 weights on CPU, CUDA or MPS on little-endian hosts. The device and PyTorch build must already support BF16 linear operations. Synthetic tests cover CPU. Identical input weights do not guarantee deterministic computation across backends.
- It skips registered shared storage, aliases such as tied embedding and output weights, shared modules, custom linear subclasses, hooked layers and unsupported layouts. It cannot detect external references or a custom parent that reads a child's `.weight` directly. Use models that call their linear layers normally.
- Apply `.to(...)` and dtype changes **before** conversion. Packed buffers must stay on CPU. The replacement changes module types and `state_dict()` keys. It does not provide checkpoint export or compatibility with original state dictionaries. Avoid hook-dependent dispatch, offloading, distributed wrappers, compilation and graph capture.
- Conversion handles layers one at a time. If an exception interrupts conversion, reload the original model before retrying.

Run the optional synthetic checks with `python3 -m unittest discover -s tests -p test_torch_adapter.py -v`. They skip when PyTorch is absent.

## Compare a local causal language model

This optional example expects a full local Transformers model folder with its tokenizer, configuration and safetensors weights. Use a fresh environment with NumPy, PyTorch 2.x and Transformers 5.x. The script runs entirely on CPU. It requests eager attention, loads local files only and disables custom model code. Use a trusted checkpoint.

```sh
python3 try_model.py path/to/model --steps 4 --repeats 3
```

The example keeps the checkpoint's declared dtype. It compares all next-token logits byte for byte before and after conversion over a fixed number of greedy steps. Each pass recomputes the full prefix without a KV cache. The times are medians after one warm-up per mode, with baseline trials first. This small check measures a different workload from the Metal benchmark.

The JSON output counts backing storage of registered parameters and buffers once, including tied weights. It omits Python objects, temporaries, allocator caches and runtime memory. Input models whose parents bypass the layer's forward method or depend on a particular module layout may need a custom adapter. Use the plain PyTorch API above for architectures outside AutoModelForCausalLM.
