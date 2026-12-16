"""Hardware-free benchmark probes also run on the supported Python floor."""

import asyncio
import tracemalloc

import pytest

from examples.benchmark_workflow_journal import benchmark as benchmark_journal
from examples.benchmark_workflow_runtime import benchmark


def test_journal_probe_reopens_mixed_history_and_restores_tracing_state():
    tracing = tracemalloc.is_tracing()
    result = asyncio.run(
        benchmark_journal(
            runs=2, nodes=2, keys=1, events=2, repeats=1, result_batch_size=2
        )
    )
    assert result["create_seconds"] >= 0
    assert result["submit_and_wait_seconds"] >= 0
    assert result["restart_seconds"] >= 0
    assert result["keyed_runs"] == 1
    assert result["result_batch_size"] == 2
    assert "prune_batch_seconds" not in result
    assert tracemalloc.is_tracing() == tracing
    if not tracing:
        assert result["restart_peak_python_bytes"] > 0


def test_journal_probe_times_only_complete_pruning_batches():
    options = dict(runs=6, nodes=1, keys=5, events=1, repeats=1)
    result = asyncio.run(benchmark_journal(**options, prune_batch_size=2))
    assert result["keyed_runs"] == 5
    assert result["prune_batch_size"] == 2
    assert result["prune_batches"] == 2
    assert result["prune_batch_seconds"] >= 0
    with pytest.raises(ValueError, match="prune batch size"):
        asyncio.run(benchmark_journal(**options, prune_batch_size=6))


def test_runtime_probe_finishes_without_leaving_background_tasks():
    async def scenario():
        result = await benchmark([8], payload_items=2, repeats=1, idle_runs=2)
        assert {
            (row["idle_runs"], row["deadline_seconds"]) for row in result["active_runs"]
        } == {(0, None), (2, None), (0, 60), (2, 60)}
        assert all(row["total_seconds"] >= 0 for row in result["active_runs"])
        eager_supported = hasattr(asyncio, "eager_task_factory")
        assert result["cancellation"][0]["supported"] is eager_supported
        queued = result["queued_cancellation"]
        assert {row["shared_resource"] for row in queued} == {True, False}
        assert all(row["cancelled_runs"] == 192 for row in queued)
        assert result["eager_completion"][0]["supported"] is eager_supported
        captured = result["scoped_checkpoint"]
        assert captured["sdk_snapshot_reads"] == 1
        assert captured["recorded_ticket"] == "capture-1"
        assert captured["sdk_progress_reads"] == 1
        assert captured["recorded_progress"] == 1
        await asyncio.sleep(0)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
