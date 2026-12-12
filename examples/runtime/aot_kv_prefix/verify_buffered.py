"""Check a page-aligned AOT artifact against online prefill on one GPU.

Put gettsw's reference gist on PYTHONPATH before running this script.
The loader runs inside a dedicated, otherwise idle SGLang scheduler.
"""

import argparse
import inspect
import json
import tempfile
import traceback
from functools import partial
from pathlib import Path
from unittest.mock import patch


def check_kv(pool, slots, artifact):
    """Compare each imported byte with its source, outside the loader timing."""
    import torch
    from aot_kv_loader import load_artifact

    _, keys, values = load_artifact(artifact)
    for name, source, buffers in (
        ("K", keys, pool.k_buffer),
        ("V", values, pool.v_buffer),
    ):
        for layer, tensor in enumerate(source):
            for start in range(0, len(slots), 4096):
                indices = slots[start : start + 4096]
                actual = buffers[layer].index_select(0, indices).cpu()
                expected = tensor[start : start + len(indices)]
                if not torch.equal(
                    actual.view(torch.uint8), expected.view(torch.uint8)
                ):
                    raise RuntimeError(
                        f"{name} mismatch at layer {layer}, tile starting at {start}"
                    )


def check_rollback(scheduler, artifact, chunk_tokens, fail_after_layers):
    """Inject a Python exception after N layers have both K and V in flight."""
    import aot_kv_loader as reference
    import streaming_kv as loader

    class TransferInterrupted(Exception):
        pass

    tree = scheduler.tree_cache
    allocator = scheduler.token_to_kv_pool_allocator
    meta, _, _ = reference.load_artifact(artifact)
    tokens = meta["token_ids"]
    key = loader._prefix_key(tree, reference, tokens)
    before = allocator.available_size()
    # K for every layer is submitted before the first V tile.
    tiles_per_layer = (len(tokens) + chunk_tokens - 1) // chunk_tokens
    interrupt_at = (meta["num_layers"] + fail_after_layers) * tiles_per_layer
    scatter = loader._scatter_tile
    writes = 0

    def interrupted_scatter(target, indices, source):
        nonlocal writes
        if writes == interrupt_at:
            raise TransferInterrupted
        scatter(target, indices, source)
        writes += 1

    with patch.object(loader, "_scatter_tile", interrupted_scatter):
        try:
            loader.load_aot_prefix_into_scheduler(
                scheduler, artifact, chunk_tokens=chunk_tokens, max_pinned_ratio=1.0
            )
        except TransferInterrupted:
            pass
        else:
            raise RuntimeError("The requested interruption never happened")

    after = allocator.available_size()
    _, cached = loader._match(tree, reference, key)
    if after != before or len(cached) or tree.protected_size():
        raise RuntimeError(
            f"Rollback failed: free slots {before} -> {after}, "
            f"matched={len(cached)}, protected={tree.protected_size()}"
        )
    return dict(
        fail_after_layers=fail_after_layers,
        tiles_submitted=writes,
        free_slots_before=before,
        free_slots_after=after,
        matched_len=len(cached),
    )


def run_worker(*args, artifact, chunk_tokens, fail_after_layers, report, **kwargs):
    from streaming_kv import load_aot_prefix_into_scheduler

    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.scheduler import Scheduler

    original_flush = Scheduler.flush_cache

    def flush_and_load(scheduler, *flush_args, **flush_kwargs):
        success = original_flush(scheduler, *flush_args, **flush_kwargs)
        if not success or not report.exists() or report.stat().st_size:
            return success
        try:
            # This isolated worker only serves the verification prompt.
            if fail_after_layers is not None:
                stats = check_rollback(
                    scheduler, artifact, chunk_tokens, fail_after_layers
                )
            else:
                stats = load_aot_prefix_into_scheduler(
                    scheduler, artifact, chunk_tokens=chunk_tokens, max_pinned_ratio=1.0
                )
                slots = stats.pop("loaded_slots")
                check_kv(
                    scheduler.token_to_kv_pool_allocator.get_kvcache(), slots, artifact
                )
            report.write_text(json.dumps(stats), encoding="utf-8")
        except Exception:
            report.write_text(
                json.dumps({"error": traceback.format_exc()}), encoding="utf-8"
            )
        return success

    # The parent requests a flush only after the online sample has finished.
    Scheduler.flush_cache = flush_and_load
    return Engine.run_scheduler_process_func(*args, **kwargs)


def next_token(engine, prompt, expected_cached):
    result = engine.generate(
        input_ids=prompt, sampling_params={"temperature": 0.0, "max_new_tokens": 1}
    )
    meta = result["meta_info"]
    if meta["prompt_tokens"] != len(prompt) or len(result["output_ids"]) != 1:
        raise RuntimeError("Expected the full prompt and one generated token")
    if meta["cached_tokens"] != expected_cached:
        raise RuntimeError(
            f"Expected {expected_cached} cached tokens, got {meta['cached_tokens']}"
        )
    return result["output_ids"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--chunk-tokens", type=int, default=32768)
    parser.add_argument(
        "--fail-after-layers",
        type=int,
        help="Interrupt after this many complete K/V layers, then retry online",
    )
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    args = parser.parse_args()
    if (
        args.page_size <= 0
        or args.chunk_tokens <= 0
        or args.chunk_tokens % args.page_size
    ):
        parser.error("Use a positive page size and a positive, page-aligned chunk size")

    from safetensors import safe_open
    from transformers import AutoTokenizer
    from verify_aot_kv import DEFAULT_SUFFIXES

    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs

    artifact = args.artifact.resolve(strict=True)
    with safe_open(str(artifact), framework="pt", device="cpu") as file:
        metadata = file.metadata()
    prefix = json.loads(metadata["token_ids"])
    if not prefix or len(prefix) % args.page_size:
        parser.error("Export a nonempty prefix aligned to --page-size")
    if args.model != metadata["model_id"]:
        parser.error(
            "--model must exactly match the model ID or path passed to the exporter"
        )
    if args.fail_after_layers is not None and not 0 < args.fail_after_layers < int(
        metadata["num_layers"]
    ):
        parser.error("--fail-after-layers must be positive and below the layer count")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = prefix + tokenizer.encode(DEFAULT_SUFFIXES[0], add_special_tokens=False)

    fields = (
        getattr(ServerArgs, "__struct_fields__", None)
        or inspect.signature(ServerArgs).parameters
    )
    graph_flags = (
        "disable_cuda_graph",
        "disable_decode_cuda_graph",
        "disable_prefill_cuda_graph",
        "disable_piecewise_cuda_graph",
    )
    with tempfile.TemporaryDirectory(prefix="aot-verify-") as directory:
        report = Path(directory) / "load.json"

        class VerificationEngine(Engine):
            run_scheduler_process_func = staticmethod(
                partial(
                    run_worker,
                    artifact=artifact,
                    chunk_tokens=args.chunk_tokens,
                    fail_after_layers=args.fail_after_layers,
                    report=report,
                )
            )

        engine = VerificationEngine(
            model_path=args.model,
            dtype=metadata["kv_dtype"],
            attention_backend="flashinfer",
            tp_size=1,
            page_size=args.page_size,
            mem_fraction_static=args.mem_fraction_static,
            disable_overlap_schedule=True,
            disable_radix_cache=False,
            **{name: True for name in graph_flags if name in fields},
        )
        try:
            online_id = next_token(engine, prompt, expected_cached=0)
            report.touch()
            engine.flush_cache()
            if not report.stat().st_size:
                raise RuntimeError(
                    "Scheduler did not confirm the cache reset and AOT load"
                )
            stats = json.loads(report.read_text(encoding="utf-8"))
            if "error" in stats:
                raise RuntimeError(stats["error"])
            if args.fail_after_layers is not None:
                # No second flush. A leaked entry must be observable on this request.
                retry_id = next_token(engine, prompt, expected_cached=0)
                if online_id != retry_id:
                    raise RuntimeError(
                        f"Next tokens differ: online={online_id}, retry={retry_id}"
                    )
                print(
                    json.dumps(
                        {
                            "next_token_id": retry_id,
                            "cached_tokens": 0,
                            "rollback": stats,
                        },
                        indent=2,
                    )
                )
                return
            if stats["matched_len"] or stats["new_len"] != len(prefix):
                raise RuntimeError(
                    "Expected the whole prefix to be loaded from the artifact"
                )
            if stats["protected_size"] != len(prefix):
                raise RuntimeError("The full prefix was not pinned")
            buffered_id = next_token(engine, prompt, expected_cached=len(prefix))
            if online_id != buffered_id:
                raise RuntimeError(
                    f"Next tokens differ: online={online_id}, AOT={buffered_id}"
                )
            print(
                json.dumps(
                    {
                        "next_token_id": online_id,
                        "cached_tokens": len(prefix),
                        "kv_bytes_match": True,
                        "loader": stats,
                    },
                    indent=2,
                )
            )
        finally:
            engine.shutdown()


if __name__ == "__main__":
    main()
