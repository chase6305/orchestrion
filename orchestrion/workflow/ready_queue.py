"""Priority/FIFO queues for ready workflow nodes."""

import heapq
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple

if TYPE_CHECKING:
    from .compiler import CompiledNode
    from .run import WorkflowRun

ReadyKey = Tuple[int, int]


class ReadyEntry(NamedTuple):
    # Descending priority, FIFO for ties.
    key: ReadyKey
    run: "WorkflowRun"
    item: "CompiledNode"


class ReadyQueue:
    """Index live entries so cancellation can remove them by key.

    Only numeric keys can remain in the heap after a removal. Purge stale
    heads eagerly and compact when stale keys occupy most of the heap.
    """

    __slots__ = ("_heap", "_entries")

    def __init__(self) -> None:
        self._heap: List[ReadyKey] = []
        # Index by sequence so lookup cost is independent of priority size.
        self._entries: Dict[int, ReadyEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: ReadyKey) -> bool:
        return key[1] in self._entries

    def push(self, entry: ReadyEntry) -> None:
        heapq.heappush(self._heap, entry.key)
        self._entries[entry.key[1]] = entry

    def peek(self) -> Optional[ReadyEntry]:
        return self._entries[self._heap[0][1]] if self._heap else None

    def pop(self) -> ReadyEntry:
        key = heapq.heappop(self._heap)
        entry = self._entries.pop(key[1])
        if len(self._heap) != len(self._entries):
            self._purge()
        return entry

    def discard(self, key: ReadyKey) -> bool:
        """Remove the entry if present and report whether the head changed."""
        if self._entries.pop(key[1], None) is None:
            return False
        head_changed = self._heap[0][1] == key[1]
        self._purge()
        return head_changed

    def _purge(self) -> None:
        if not self._entries:
            self._heap.clear()
        elif len(self._heap) > 2 * len(self._entries) + 32:
            self._heap = [entry.key for entry in self._entries.values()]
            heapq.heapify(self._heap)
        else:
            while self._heap[0][1] not in self._entries:
                heapq.heappop(self._heap)

    def clear(self) -> None:
        self._heap.clear()
        self._entries.clear()
