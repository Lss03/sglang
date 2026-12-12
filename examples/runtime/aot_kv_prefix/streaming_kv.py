"""Bounded host staging for the SGLang #53151 reference loader.

Put gettsw's aot_kv_loader.py on PYTHONPATH. Run the loader on the scheduler
thread with exclusive access to the allocator and the radix tree. This prototype
supports one CUDA device (TP=1) and unquantized NHD BF16/FP16 KV pools.
"""

from __future__ import annotations

from array import array
from pathlib import Path
from time import perf_counter

import torch

DEFAULT_CHUNK_TOKENS = 32 * 1024


def _elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def _allocate_pinned(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)


def _scatter_tile(target, indices, source):
    """Fault-injection point for a recoverable failure during a KV write."""
    target.index_copy_(0, indices, source)


class KVStager:
    """Stream one layer of K or V at a time through a single GPU scratch tile."""

    def __init__(self, k, v, *, chunk_tokens=DEFAULT_CHUNK_TOKENS, num_buffers=2):
        if not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be a positive integer")
        if not isinstance(num_buffers, int) or num_buffers not in (1, 2):
            raise ValueError("Use two buffers, or one for the single-buffer control")
        if (
            k.ndim != 4
            or k.shape != v.shape
            or not all(k.shape)
            or k.device.type != "cpu"
            or v.device.type != "cpu"
            or k.dtype != v.dtype
            or k.dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                "Expected paired CPU BF16/FP16 tensors [layers, tokens, heads, dim]"
            )
        self.sources = (k, v)
        self.layers, self.length, self.heads, self.width = k.shape
        self.dtype = k.dtype
        self.chunk_tokens = chunk_tokens
        self.num_buffers = num_buffers
        self.metrics = {
            "chunk_tokens": chunk_tokens,
            "num_buffers": num_buffers,
            "num_chunks": 0,
            "pinned_buffer_bytes": 0,
            "device_scratch_bytes": 0,
            "payload_bytes": 0,
            "host_alloc_ms": 0.0,
            "host_fill_ms": 0.0,
            "host_wait_ms": 0.0,
            "h2d_ms": 0.0,
            "scatter_ms": 0.0,
            "stream_span_ms": 0.0,
            "streaming_wall_ms": 0.0,
            "pin_memory_ms": 0.0,
            "h2d_scatter_ms": 0.0,
        }

    def _tiles(self, pool, start, end):
        # Walk each mapped tensor contiguously, first all K layers, then all V.
        for source, targets in zip(self.sources, (pool.k_buffer, pool.v_buffer)):
            for layer, target in enumerate(targets):
                for lo in range(start, end, self.chunk_tokens):
                    hi = min(lo + self.chunk_tokens, end)
                    yield source[layer, lo:hi], target, slice(lo - start, hi - start)

    def scatter(self, kv_pool, new_slots, start, end):
        """Finish every queued write to the reserved slots before returning."""
        wall_start = perf_counter()
        if (
            not 0 <= start < end <= self.length
            or new_slots.ndim != 1
            or new_slots.numel() != end - start
            or new_slots.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected one allocated slot per uncached token")
        for buffers in (kv_pool.k_buffer, kv_pool.v_buffer):
            if len(buffers) != self.layers:
                raise ValueError("Target layer count mismatch")
            for buf in buffers:
                if (
                    buf.ndim != 3
                    or buf.shape[1:] != (self.heads, self.width)
                    or buf.dtype != self.dtype
                    or buf.device != new_slots.device
                ):
                    raise ValueError(
                        "Expected matching NHD buffers and on-device slots"
                    )

        stats = self.metrics
        capacity = min(self.chunk_tokens, end - start)
        shape = (capacity, self.heads, self.width)
        alloc_start = perf_counter()
        host = [_allocate_pinned(shape, self.dtype) for _ in range(self.num_buffers)]
        stats["host_alloc_ms"] = _elapsed_ms(alloc_start)
        tile_bytes = host[0].numel() * host[0].element_size()
        stats["pinned_buffer_bytes"] = self.num_buffers * tile_bytes
        stats["device_scratch_bytes"] = tile_bytes
        stats["payload_bytes"] = (
            2 * self.layers * (end - start) * (tile_bytes // capacity)
        )

        def event():
            return torch.cuda.Event(enable_timing=True)

        def finish(events):
            begin, copied, done = events
            wait_start = perf_counter()
            done.synchronize()
            stats["host_wait_ms"] += _elapsed_ms(wait_start)
            stats["h2d_ms"] += begin.elapsed_time(copied)
            stats["scatter_ms"] += copied.elapsed_time(done)

        stream = torch.cuda.Stream(device=new_slots.device)
        stream.wait_stream(torch.cuda.current_stream(new_slots.device))
        try:
            with torch.cuda.stream(stream):
                indices = new_slots.to(dtype=torch.long)
                scratch = torch.empty(shape, dtype=self.dtype, device=new_slots.device)
                events = [(event(), event(), event()) for _ in host]
                first = event()
                tiles = self._tiles(kv_pool, start, end)
                for index, (source, target, span) in enumerate(tiles):
                    slot = index % self.num_buffers
                    if index >= self.num_buffers:
                        # A DMA read of the other host buffer may still be in flight.
                        finish(events[slot])
                    fill_start = perf_counter()
                    staged = host[slot][: len(source)]
                    staged.copy_(source)
                    stats["host_fill_ms"] += _elapsed_ms(fill_start)
                    tile = scratch[: len(source)]
                    begin, copied, done = events[slot]
                    if index == 0:
                        first.record(stream)
                    begin.record(stream)
                    tile.copy_(staged, non_blocking=True)
                    copied.record(stream)
                    _scatter_tile(target, indices[span], tile)
                    done.record(stream)
                    stats["num_chunks"] += 1
                # Even a one-token tail has both K and V, so each slot was used.
                for pending in events:
                    finish(pending)
                stats["stream_span_ms"] = first.elapsed_time(done)
        finally:
            # An exception can occur between enqueueing DMA and recording 'done'.
            # Drain the entire stream before the caller can recycle any KV slots.
            stream.synchronize()
        stats["streaming_wall_ms"] = _elapsed_ms(wall_start)
        stats["pin_memory_ms"] = stats["host_alloc_ms"] + stats["host_fill_ms"]
        stats["h2d_scatter_ms"] = stats["h2d_ms"] + stats["scatter_ms"]
        return dict(stats)


def _prefix_key(tree, reference, tokens):
    # The older materialized MatchResult API used list-backed radix keys.
    if hasattr(tree, "path_device_indices"):
        tokens = array("q", tokens)
    return reference.RadixKey(tokens)


def _match(tree, reference, key):
    match = tree.match_prefix(reference.MatchPrefixParams(key=key))
    node = match.last_device_node
    if hasattr(tree, "path_device_indices"):
        return node, tree.path_device_indices(node)
    return node, match.device_indices


def load_aot_prefix_into_scheduler(
    scheduler,
    artifact_path: str | Path,
    tp_rank: int = 0,
    pin: bool = True,
    max_pinned_ratio: float = 0.20,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    num_buffers: int = 2,
) -> dict:
    """Load the page-aligned prefix, reusing any previously cached slots.

    The public arguments and timing keys follow gettsw's reference loader.
    disk_to_host_ms covers opening the mapped tensors. Page faults during
    staging are included in host_fill_ms. CPU and GPU times may overlap.
    """
    import aot_kv_loader as reference

    total_start = perf_counter()
    if tp_rank != 0 or getattr(scheduler, "tp_size", 1) != 1:
        raise NotImplementedError("The double-buffered prototype requires TP=1")
    if not 0 <= max_pinned_ratio <= 1:
        raise ValueError("max_pinned_ratio must be between zero and one")
    tree = scheduler.tree_cache
    allocator = scheduler.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    if getattr(tree, "disable", False) or getattr(tree, "is_eagle", False):
        raise ValueError("An enabled, token-based RadixCache is required")
    if getattr(pool, "use_hnd", False) or getattr(pool, "is_quantized_kv_cache", False):
        raise ValueError("Only unquantized NHD pools are supported")

    disk_start = perf_counter()
    meta, k, v = reference.load_artifact(artifact_path)
    disk_ms = _elapsed_ms(disk_start)
    fingerprint_start = perf_counter()
    pool_dtype = pool.store_dtype if hasattr(pool, "store_dtype") else pool.dtype
    reference.validate_fingerprint(
        meta, scheduler.model_config, scheduler.tokenizer, pool_dtype
    )
    expected_shape = (
        meta["num_layers"],
        len(meta["token_ids"]),
        meta["num_kv_heads"],
        meta["head_dim"],
    )
    expected_dtype = meta["kv_dtype"].removeprefix("torch.")
    if (
        k.shape != expected_shape
        or str(k.dtype).removeprefix("torch.") != expected_dtype
    ):
        raise ValueError("KV tensor shape or dtype disagrees with the metadata")
    stage = KVStager(k, v, chunk_tokens=chunk_tokens, num_buffers=num_buffers)
    fingerprint_ms = _elapsed_ms(fingerprint_start)

    page_size = allocator.page_size
    length = stage.length // page_size * page_size
    if length == 0:
        raise ValueError("Prefix cannot fill one page")
    key = _prefix_key(tree, reference, meta["token_ids"][:length])
    _, existing = _match(tree, reference, key)
    matched = len(existing)
    if matched % page_size or matched > length:
        raise ValueError("RadixCache returned a non-aligned or oversized match")
    if pin:
        # Conservatively count the entire path, including previously cached
        # nodes that may still be evictable. Never project more than the pool.
        capacity = pool.size if hasattr(pool, "size") else allocator.available_size()
        projected = min(capacity, tree.protected_size() + length)
        if projected > int(capacity * max_pinned_ratio):
            raise MemoryError("Prefix exceeds the configured pin budget")

    metrics = dict(stage.metrics)
    new_len = length - matched
    insert_start = perf_counter()
    if new_len:
        new_slots = allocator.alloc(new_len)
        if new_slots is None:
            raise MemoryError(f"Cannot allocate {new_len} KV slots")
        try:
            metrics = stage.scatter(pool, new_slots, matched, length)
            indices = torch.cat((existing, new_slots)) if matched else new_slots
            insert_start = perf_counter()
            params = reference.InsertParams(key=key, value=indices)
            if hasattr(params, "inserted_len"):
                params.inserted_len = matched
            if hasattr(params, "prev_prefix_len"):
                params.prev_prefix_len = matched
        except BaseException:
            allocator.free(new_slots)
            raise
        try:
            tree.insert(params)
        except BaseException:
            # A tree operation can fail after accepting ownership. Only free
            # slots if a fresh lookup still sees the original match.
            _, after = _match(tree, reference, key)
            if len(after) == matched:
                allocator.free(new_slots)
            raise
    node, slots = _match(tree, reference, key)
    if len(slots) != length:
        if new_len and len(slots) == matched:
            allocator.free(new_slots)
        raise RuntimeError("RadixCache did not publish the full prefix")
    if pin:
        tree.inc_lock_ref(node)
    metrics.update(
        disk_to_host_ms=disk_ms,
        fingerprint_ms=fingerprint_ms,
        radix_insert_ms=_elapsed_ms(insert_start),
        aligned_len=length,
        matched_len=matched,
        new_len=new_len,
        page_size=page_size,
        protected_size=int(tree.protected_size()),
        loaded_slots=slots,
        aot_total_ms=_elapsed_ms(total_start),
    )
    return metrics
