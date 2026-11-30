"""Priority/FIFO queues for ready workflow nodes."""

import heapq
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from .compiler import CompiledNode
    from .run import WorkflowRun


class ReadyNode:
    """Payload shared by the candidate queue and every claimed resource."""

    __slots__ = ("run", "item", "dispatch_queued", "resource_count")

    def __init__(self, run: "WorkflowRun", item: "CompiledNode") -> None:
        self.run: Optional["WorkflowRun"] = run
        self.item: Optional["CompiledNode"] = item
        self.dispatch_queued = False
        self.resource_count = 0

    def retire(self) -> None:
        """Release the definition while its rank waits for compaction."""
        self.run = self.item = None


# Descending priority, then engine-wide FIFO sequence.
ReadyEntry = Tuple[int, int, ReadyNode]


class ReadyQueue:
    """Bound the slots left behind when nodes are cancelled out of order."""

    __slots__ = ("_heap", "_live")

    def __init__(self) -> None:
        self._heap: List[ReadyEntry] = []
        self._live = 0

    def __len__(self) -> int:
        return self._live

    def push(self, entry: ReadyEntry) -> None:
        heapq.heappush(self._heap, entry)
        self._live += 1

    def peek(self) -> Optional[ReadyEntry]:
        return self._heap[0] if self._heap else None

    def pop(self) -> ReadyEntry:
        entry = heapq.heappop(self._heap)
        self._live -= 1
        if len(self._heap) != self._live:
            self._purge()
        return entry

    def remove_retired(self, count: int) -> bool:
        """Account for retired entries and report whether the head changed."""
        self._live -= count
        head_changed = self._heap[0][2].run is None
        self._purge()
        return head_changed

    def _purge(self) -> None:
        if not self._live:
            self._heap.clear()
        elif len(self._heap) > self._live + max(self._live // 2, 32):
            self._heap = [entry for entry in self._heap if entry[2].run is not None]
            heapq.heapify(self._heap)
        else:
            while self._heap[0][2].run is None:
                heapq.heappop(self._heap)

    def clear(self) -> None:
        self._heap.clear()
        self._live = 0
