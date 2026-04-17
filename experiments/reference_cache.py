"""Trivial reference prefix cache for differential testing.

Pure-Python, O(L) per lookup, no reclamation cleverness. It exists so
we can assert that BCR-memory-2 produces *exactly* the same (match_len,
matched_values) tuples on every operation. Any divergence between the
two is a bug in BCR-memory-2 we care about — the reference is by
construction correct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass
class ReferenceCache:
    block_size: int
    # dict[tuple(tokens)] -> value (most-recent insert wins).
    _by_block: Dict[Tuple[int, ...], int] = field(default_factory=dict)
    # child[parent_key] -> set(child_key). Models the trie.
    _children: Dict[Tuple[int, ...], Dict[Tuple[int, ...], None]] = field(
        default_factory=dict
    )
    # refcount per block value, for the SGLang surface.
    _refcounts: Dict[int, int] = field(default_factory=dict)

    def _key_for(self, tokens: Sequence[int], block_idx: int) -> Tuple[int, ...]:
        # Block-aware trie key: the cumulative tokens up through this block.
        end = (block_idx + 1) * self.block_size
        return tuple(tokens[:end])

    def insert(self, tokens: Sequence[int], values: Sequence[int]) -> int:
        complete = len(tokens) // self.block_size
        n = min(complete, len(values))
        for i in range(n):
            key = self._key_for(tokens, i)
            self._by_block[key] = int(values[i])
            self._refcounts[int(values[i])] = self._refcounts.get(int(values[i]), 0) + 1
            if i > 0:
                parent = self._key_for(tokens, i - 1)
                self._children.setdefault(parent, {})[key] = None
        return n

    def match_prefix(self, tokens: Sequence[int]) -> Tuple[int, List[int]]:
        complete = len(tokens) // self.block_size
        matched = []
        for i in range(complete):
            key = self._key_for(tokens, i)
            val = self._by_block.get(key)
            if val is None:
                break
            matched.append(val)
        return len(matched) * self.block_size, matched

    def evict(self, value: int) -> bool:
        # Find the block key holding this value.
        target_key = None
        for k, v in self._by_block.items():
            if v == value:
                target_key = k
                break
        if target_key is None:
            return False
        del self._by_block[target_key]
        self._refcounts.pop(int(value), None)
        return True

    def acquire(self, values):
        for v in values:
            self._refcounts[int(v)] = self._refcounts.get(int(v), 0) + 1

    def release(self, values):
        for v in values:
            iv = int(v)
            c = self._refcounts.get(iv, 0)
            if c <= 1:
                self._refcounts.pop(iv, None)
            else:
                self._refcounts[iv] = c - 1

    def refcount(self, value: int) -> int:
        return self._refcounts.get(int(value), 0)

    def reset(self):
        self._by_block.clear()
        self._children.clear()
        self._refcounts.clear()
