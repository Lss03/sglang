# Double-buffered AOT KV prefix loader

This example is for testing [SGLang #53151](https://github.com/sgl-project/sglang/issues/53151).
It uses [gettsw's artifact format and fingerprint checks](https://gist.github.com/gettsw/fcd9f528b8cb75c4bb13788e358c65ef)
and keeps the experiment outside the serving path. It targets a single idle
scheduler, TP=1, a token-based RadixCache, and an unquantized NHD KV pool.
The original experiments used Qwen3-8B BF16. Multi-GPU loading is untested.

## CPU tests

From the repository root, in an environment with PyTorch and pytest, run

```bash
cd examples/runtime/aot_kv_prefix
python -m pytest -q test_streaming_kv.py
```

The tests use real CPU tensors with simulated CUDA events, an allocator and a
radix tree. They cover buffer reuse, a short last tile, full and partial cache
hits, fingerprint rejection, pinned allocation failure and interrupted scatter.
The retry test checks that a second AOT load succeeds after an interruption.

## Single-GPU check with a 4K prefix

Start at the repository root in a Linux environment with a working CUDA
installation of SGLang at [5d521f0](https://github.com/sgl-project/sglang/commit/5d521f0d2a2be2b89e813776b07d1a826e1f5014),
FlashInfer, Transformers, Accelerate and safetensors. Use a dedicated worker.
The exporter and verifier must use the same model ID or local model path.
The following commands pin the reference scripts to the revision used in the
original experiments.

```bash
work=$(mktemp -d)
ref="$work/reference"
git clone https://gist.github.com/fcd9f528b8cb75c4bb13788e358c65ef.git "$ref"
git -C "$ref" checkout --detach 75dc9f3f3f492e20dc7488fb965c8947beb7520a
export PYTHONPATH="$ref:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"

cd examples/runtime/aot_kv_prefix
model=Qwen/Qwen3-8B
artifact="$work/prefix_4k.safetensors"
python "$ref/export_kv_prefix.py" --model "$model" --prefix-len 4096 \
    --dtype bfloat16 --attn-impl eager --output "$artifact"
python verify_buffered.py --model "$model" --artifact "$artifact" --page-size 16
```

The verifier first runs a greedy online request, clears the cache, imports the
prefix and checks every imported byte against the artifact. It sends the same
prompt again and requires 4,096 cached tokens and the same greedy next token.
Look for `"kv_bytes_match": true` in the JSON output. Pass `--chunk-tokens 1024`
to split each 4K layer into four tiles per tensor.

### Interrupt a transfer and retry online

In the same shell and directory, reuse the artifact from the previous step.

```bash
python verify_buffered.py --model "$model" --artifact "$artifact" \
    --page-size 16 --fail-after-layers 3
```

This exercises the [failure case raised by Raj102002](https://github.com/sgl-project/sglang/issues/53151#issuecomment-7596327120).
The loader walks all K layers first, then all V layers. The verifier raises a
Python exception in `_scatter_tile` just before the first V write for the fourth
layer. At that point three layers have had both K and V submitted. The loader
drains its CUDA stream before returning only the newly reserved slots. It
inserts the prefix into RadixCache only after all transfers succeed.

The check requires equal free-slot counts before and after the failed load,
zero matched tokens and zero protected tokens. It then sends the same prompt
**without another cache flush**. The retry must report `"cached_tokens": 0` and
produce the same greedy next token as the clean online request. The check
models a recoverable exception during transfer. Fatal CUDA errors and arbitrary
failures inside RadixCache insertion are outside its scope.

The GPU commands are reproduction steps. The packaged verifier and its online
retry still need a hardware run.

## Buffer sizing and timing

[`load_aot_prefix_into_scheduler`](streaming_kv.py) defaults to two pinned
host buffers of up to 32,768 tokens each and one GPU scratch tile. While one
tile is in flight, the CPU can fill the other buffer. CUDA events guard reuse.
For a shorter uncached prefix the buffers shrink to the number of tokens being
loaded. The loader imports only complete pages.

For Qwen3-8B BF16 one 32K tile holds `32768 × 8 × 128 × 2` bytes, or 64 MiB.
Two tiles use 128 MiB of pinned host staging capacity. The GPU scratch tile
uses another 64 MiB. These are logical buffer sizes. Peak process memory
also depends on the model, KV pool, allocator and other allocations.
The verifier allows the isolated worker to pin up to its full KV pool in
RadixCache. The loader's default limit is 20%.

`aot_total_ms` covers artifact open through prefix pinning and excludes the
byte check and generation. With a mapped file, page faults can occur in
`host_fill_ms`. CPU and GPU intervals can overlap.

## Original 256K measurements

The [original runs](https://github.com/sgl-project/sglang/issues/53151#issuecomment-7348292437)
used an RTX PRO 6000 Blackwell Server Edition, Qwen3-8B BF16 with YaRN ×8,
TP=1, page size 16 and a 36 GiB KV artifact. The model was warm and RadixCache
was empty. Linux file-page residency was 0% for cold runs and 100% for warm
runs. Times end when the entire prefix is pinned and ready. Slashes separate
individual runs. These measurements predate this standalone verifier.

| Chunk size | Buffers | Pinned staging | Cold file | Warm file |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 64 MiB | 6.20 s | 3.45 s |
| 8K | 2 | 32 MiB | 5.85 s | 2.82 s |
| 32K | 2 | 128 MiB | 5.52 / 5.46 s | 2.93 / 3.30 s |
| 128K | 2 | 512 MiB | 5.49 s | 2.99 s |

The 32K and 128K pairs had similar cold times. The 32K pair used a quarter
of the pinned staging space, which is why it is the default here.
