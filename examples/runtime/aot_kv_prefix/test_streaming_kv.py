"""CPU checks for the prototype's staging, publication and rollback protocol.

Copies execute on real CPU tensors. The fake CUDA timeline checks host reuse
and cleanup ordering. It cannot establish actual DMA overlap or model output.
"""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import streaming_kv as loader
import torch
from verify_buffered import check_rollback


class CopyTimeline:
    """Track in-flight host reads even though the actual CPU copies are eager."""

    def __init__(self, monkeypatch):
        self.submitted = 0
        self.completed = 0
        self.drained = False
        self.host_buffers = []
        self.pending = {}
        self.sources = []
        original_copy = torch.Tensor.copy_

        def allocate_host(shape, dtype):
            result = torch.empty(shape, dtype=dtype)
            # Keep addresses unique when retrying in the same test.
            self.host_buffers.append(result)
            self.pending[result.data_ptr()] = 0
            return result

        def copy(destination, source, non_blocking=False):
            if destination.data_ptr() in self.pending:
                assert self.pending[destination.data_ptr()] <= self.completed, (
                    "host buffer refilled before its previous copy completed"
                )
            if source.data_ptr() in self.pending:
                assert non_blocking
                self.drained = False
                self.submitted += 1
                self.pending[source.data_ptr()] = self.submitted
                self.sources.append(source.data_ptr())
            return original_copy(destination, source)

        class Event:
            def __init__(event, enable_timing=False):
                event.position = 0

            def record(event, stream=None):
                event.position = self.submitted

            def synchronize(event):
                self.completed = max(self.completed, event.position)

            def elapsed_time(event, other):
                return 0.0

        monkeypatch.setattr(loader, "_allocate_pinned", allocate_host)
        monkeypatch.setattr(torch.Tensor, "copy_", copy)
        monkeypatch.setattr(torch.cuda, "Stream", lambda device: self)
        monkeypatch.setattr(torch.cuda, "stream", nullcontext)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device: self)
        monkeypatch.setattr(torch.cuda, "Event", Event)

    def wait_stream(self, other):
        pass

    def synchronize(self):
        self.completed = self.submitted
        self.drained = True


@pytest.fixture
def case(monkeypatch):
    timeline = CopyTimeline(monkeypatch)
    # The final three tokens are a partial page. Physical pages are shuffled.
    keys = torch.arange(4 * 19 * 2, dtype=torch.bfloat16).reshape(4, 19, 1, 2)
    values = -(keys + 1)
    meta = dict(
        token_ids=list(range(19)),
        num_layers=4,
        num_kv_heads=1,
        head_dim=2,
        kv_dtype="bfloat16",
    )
    reference = SimpleNamespace(
        load_artifact=lambda path: (meta, keys, values),
        validate_fingerprint=Mock(),
        RadixKey=tuple,
        MatchPrefixParams=SimpleNamespace,
        InsertParams=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "aot_kv_loader", reference)
    pool = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=keys.dtype,
        size=128,
        k_buffer=torch.zeros(4, 128, 1, 2, dtype=keys.dtype),
        v_buffer=torch.zeros(4, 128, 1, 2, dtype=keys.dtype),
    )
    slots = torch.tensor([32, 33, 34, 35, 4, 5, 6, 7, 20, 21, 22, 23, 8, 9, 10, 11])
    tree = SimpleNamespace(
        slots=slots[:0],
        protected_size=lambda: 0,
        inc_lock_ref=Mock(),
        match_prefix=lambda params: SimpleNamespace(last_device_node=tree),
        path_device_indices=lambda node: node.slots,
    )

    def insert(params):
        assert timeline.completed == timeline.submitted
        assert len(params.key) == len(params.value) == len(slots)
        tree.slots = params.value.clone()

    tree.insert = Mock(side_effect=insert)

    def release(reserved):
        if timeline.submitted:
            assert timeline.drained, "slots freed before stream synchronization"
        torch.testing.assert_close(reserved, slots[len(tree.slots) :])

    allocator = SimpleNamespace(
        page_size=4,
        get_kvcache=lambda: pool,
        available_size=lambda: pool.size - len(tree.slots),
        alloc=Mock(side_effect=lambda count: slots[len(tree.slots) :][:count].clone()),
        free=Mock(side_effect=release),
    )
    scheduler = SimpleNamespace(
        tree_cache=tree,
        token_to_kv_pool_allocator=allocator,
        model_config=object(),
        tokenizer=object(),
        tp_size=1,
    )

    def load(**kwargs):
        return loader.load_aot_prefix_into_scheduler(
            scheduler, "fixture.safetensors", **kwargs
        )

    return SimpleNamespace(
        scheduler=scheduler,
        load=load,
        timeline=timeline,
        tree=tree,
        allocator=allocator,
        pool=pool,
        keys=keys,
        values=values,
        slots=slots,
        reference=reference,
    )


@pytest.mark.parametrize("matched", [0, 4])
def test_failed_scatter_releases_only_reserved_slots_then_retries(
    case, monkeypatch, matched
):
    case.tree.slots = case.slots[:matched]
    scatter = loader._scatter_tile
    writes = 0

    def fail_after_three_pairs(target, indices, source):
        nonlocal writes
        # One chunk per layer, all four K layers followed by all four V layers.
        if writes == 7:
            raise RuntimeError("injected scatter failure")
        scatter(target, indices, source)
        writes += 1

    with monkeypatch.context() as patch:
        patch.setattr(loader, "_scatter_tile", fail_after_three_pairs)
        with pytest.raises(RuntimeError, match="injected scatter failure"):
            case.load()

    assert writes == 7
    case.allocator.alloc.assert_called_once_with(16 - matched)
    case.allocator.free.assert_called_once()
    case.tree.insert.assert_not_called()
    case.tree.inc_lock_ref.assert_not_called()
    torch.testing.assert_close(case.tree.slots, case.slots[:matched])

    result = case.load()
    assert result["matched_len"] == matched
    assert result["new_len"] == 16 - matched
    assert result["chunk_tokens"] == 32768
    assert result["num_buffers"] == 2
    case.tree.insert.assert_called_once()
    case.tree.inc_lock_ref.assert_called_once()
    case.allocator.free.assert_called_once()
    torch.testing.assert_close(result["loaded_slots"], case.slots)
    for target, source in (
        (case.pool.k_buffer, case.keys),
        (case.pool.v_buffer, case.values),
    ):
        assert target[:, case.slots[:matched]].count_nonzero() == 0
        torch.testing.assert_close(
            target[:, case.slots[matched:]], source[:, matched:16]
        )


@pytest.mark.parametrize("buffers", [1, 2])
def test_buffer_reuse_and_short_final_chunk(case, buffers):
    result = case.load(chunk_tokens=6, num_buffers=buffers)
    sources = case.timeline.sources
    assert len(case.timeline.host_buffers) == len(set(sources)) == buffers
    assert sources == sources[:buffers] * (24 // buffers)
    assert result["num_chunks"] == 24  # 4 layers × K/V × chunks of 6, 6 and 4
    assert (
        result["pinned_buffer_bytes"] == buffers * 6 * 1 * 2 * case.keys.element_size()
    )
    torch.testing.assert_close(case.pool.k_buffer[:, case.slots], case.keys[:, :16])
    torch.testing.assert_close(case.pool.v_buffer[:, case.slots], case.values[:, :16])


def test_rollback_probe_counts_tiles_and_detects_leaks(case):
    meta, keys, values = case.reference.load_artifact("fixture.safetensors")
    aligned = dict(meta, token_ids=meta["token_ids"][:16])
    case.reference.load_artifact = lambda path: (aligned, keys[:, :16], values[:, :16])
    result = check_rollback(case.scheduler, "fixture.safetensors", 8, 3)
    assert result["tiles_submitted"] == 14  # (4 K layers + 3 V layers) x 2 tiles
    assert result["matched_len"] == 0
    case.allocator.free.assert_called_once()
    case.tree.insert.assert_not_called()

    case.allocator.available_size = Mock(side_effect=[128, 112])
    with pytest.raises(RuntimeError, match="free slots 128 -> 112"):
        check_rollback(case.scheduler, "fixture.safetensors", 8, 3)


def test_fingerprint_mismatch_precedes_reservation(case):
    case.reference.validate_fingerprint.side_effect = ValueError("bad fingerprint")
    with pytest.raises(ValueError, match="bad fingerprint"):
        case.load()
    case.allocator.alloc.assert_not_called()
    case.tree.insert.assert_not_called()


def test_pinned_allocation_failure_returns_reservation(case, monkeypatch):
    def fail_allocation(shape, dtype):
        raise MemoryError("injected pinned allocation failure")

    monkeypatch.setattr(loader, "_allocate_pinned", fail_allocation)
    with pytest.raises(MemoryError, match="injected pinned allocation failure"):
        case.load()
    assert case.timeline.submitted == 0
    case.allocator.free.assert_called_once()
    case.tree.insert.assert_not_called()
    case.tree.inc_lock_ref.assert_not_called()


def test_full_hit_pins_without_copy_or_reinsertion(case):
    case.tree.slots = case.slots
    result = case.load()
    assert result["matched_len"] == 16
    assert result["new_len"] == result["pinned_buffer_bytes"] == 0
    case.allocator.alloc.assert_not_called()
    case.tree.insert.assert_not_called()
    case.tree.inc_lock_ref.assert_called_once()
