"""Measure durable no-op workflows, repeated restarts and optional key pruning.

Run: python -m examples.benchmark_workflow_journal --runs 16 --nodes 8 --keys 4
Each run writes real SQLite transactions to a temporary directory.
"""

import argparse
import asyncio
import gc
import json
import platform
import sqlite3
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from orchestrion.workflow import (
    Action,
    Node,
    RunStatus,
    SQLiteJournal,
    Workflow,
    WorkflowEngine,
)


async def _noop(context, inputs):
    return None


async def _write(path, runs, nodes, keys, events, mode, result_batch_size):
    graph = Workflow(tuple(Node(str(i), "noop") for i in range(nodes)))
    samples = []
    # Keep the default probe usable against versions before group commits.
    options = {} if result_batch_size == 1 else {"result_batch_size": result_batch_size}
    start = time.perf_counter()
    with SQLiteJournal(
        path, max_events_per_run=events, journal_mode=mode, **options
    ) as journal:
        create_seconds = time.perf_counter() - start
        async with WorkflowEngine(
            [Action("noop", _noop)],
            journal=journal,
            max_nodes_per_run=nodes,
            max_idempotency_keys=max(1, keys),
        ) as engine:
            for i in range(runs):
                key = str(i) if i < keys else None
                start = time.perf_counter()
                run = engine.submit(graph, idempotency_key=key)
                result = await run.wait(120)
                samples.append(time.perf_counter() - start)
                assert result.status == RunStatus.SUCCEEDED
            assert len(journal.events(run.run_id)) == min(events, 2 * nodes + 2)
        return journal.journal_mode, create_seconds, statistics.median(samples)


async def _restart(path, keys, events, mode):
    # Collect cycles from the preceding engine outside the measurement.
    gc.collect()
    start = time.perf_counter()
    with SQLiteJournal(path, max_events_per_run=events, journal_mode=mode) as journal:
        async with WorkflowEngine(
            [], journal=journal, max_idempotency_keys=max(1, keys)
        ) as engine:
            elapsed = time.perf_counter() - start
            assert engine.scheduler_snapshot()["idempotency_keys"]["retained"] == keys
            return elapsed


async def _prune(path, keys, events, mode, batch_size):
    """Time only complete batches and check retained keys after a fresh open."""
    gc.collect()
    samples = []
    with SQLiteJournal(path, max_events_per_run=events, journal_mode=mode) as journal:
        async with WorkflowEngine(
            [], journal=journal, max_idempotency_keys=keys
        ) as engine:
            for keep in range(keys - batch_size, -1, -batch_size):
                start = time.perf_counter()
                removed = engine.prune_idempotency_keys(keep)
                samples.append(time.perf_counter() - start)
                assert removed == batch_size
    await _restart(path, keys % batch_size, events, mode)
    return {
        "prune_batch_size": batch_size,
        "prune_batches": len(samples),
        "prune_batch_seconds": statistics.median(samples),
    }


async def benchmark(
    runs: int,
    nodes: int,
    keys: int,
    events: int,
    repeats: int,
    mode: str = "auto",
    result_batch_size: int = 1,
    prune_batch_size: int = 0,
) -> dict:
    """Measure submission, restart and optionally removal of settled keys."""
    if not 0 <= prune_batch_size <= keys:
        raise ValueError("prune batch size must be between zero and keys")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "history.db"
        selected, create_seconds, write_seconds = await _write(
            path, runs, nodes, keys, events, mode, result_batch_size
        )
        restarts = [await _restart(path, keys, events, mode) for _ in range(repeats)]
        # Keep allocation tracing separate from wall-clock measurements.
        peak = None
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            try:
                await _restart(path, keys, events, mode)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        report = {
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "journal_mode": selected,
            "runs": runs,
            "nodes_per_run": nodes,
            "keyed_runs": keys,
            "max_events_per_run": events,
            "result_batch_size": result_batch_size,
            "create_seconds": create_seconds,
            "submit_and_wait_seconds": write_seconds,
            "restart_repeats": repeats,
            "restart_seconds": statistics.median(restarts),
            "restart_peak_python_bytes": peak,
        }
        if prune_batch_size:
            report.update(await _prune(path, keys, events, mode, prune_batch_size))
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=8)
    parser.add_argument("--keys", type=int, default=0)
    parser.add_argument("--events", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mode", choices=("auto", "delete", "wal"), default="auto")
    parser.add_argument("--result-batch-size", type=int, default=1)
    parser.add_argument(
        "--prune-batch-size",
        type=int,
        default=0,
        help="time removal of this many completed keys per batch (0 disables)",
    )
    args = parser.parse_args()
    if min(args.runs, args.nodes, args.events, args.repeats) < 1:
        parser.error("runs, nodes, events and repeats must be positive")
    if not 0 <= args.keys <= args.runs:
        parser.error("keys must be between zero and runs")
    if args.result_batch_size < 1:
        parser.error("result batch size must be positive")
    if not 0 <= args.prune_batch_size <= args.keys:
        parser.error("prune batch size must be between zero and keys")
    print(json.dumps(asyncio.run(benchmark(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
