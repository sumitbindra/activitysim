"""
The compiled loops of packed skims (``skim_packed.py``, which describes the format). The only place
that needs Numba, and imported only when packed skims are used.

Nothing here depends on a model, its specs or its skims: Numba compiles these three functions once per
machine and keeps the result on disk.
"""

from __future__ import annotations

import functools

import numba
import numpy as np

njit = functools.partial(numba.njit, error_model="numpy", cache=True)
U = np.uint64
ODD = 65535  # in place of a value that two bytes can't hold: it is in the list of odd values
AHEAD = 16  # zone pairs


@njit(inline="always")
def _ones(x):
    """How many bits of a 64-bit number are set."""
    x = x - ((x >> U(1)) & U(0x5555555555555555))
    x = (x & U(0x3333333333333333)) + ((x >> U(2)) & U(0x3333333333333333))
    return (((x + (x >> U(4))) & U(0x0F0F0F0F0F0F0F0F)) * U(0x0101010101010101)) >> U(56)


@njit(inline="always")
def _code(v, scale):
    """The whole number from 1 to 65534 that gives back exactly ``v`` when divided by ``scale``; ODD if none does."""
    q = np.rint(np.float64(v) * np.float64(scale))
    if q > 0.0 and q < ODD and np.float32(np.uint16(q)) / scale == v:
        return np.uint16(q)
    return np.uint16(ODD)


@njit
def survey(values, scale):
    """How many of a skim's values aren't zero, and how many of those have no code at this scale."""
    bits = values.view(np.uint32)
    filled = odd = 0
    for i in range(len(values)):
        if bits[i] != 0:  # (minus zero isn't zero here: it comes back as it was)
            filled += 1
            odd += _code(values[i], scale) == ODD
    return filled, odd


@njit
def pack(block, first, scale, narrow, words, heads, values, at, odd_at, odd, odds):
    """Pack a block (skims x zone pairs, starting at zone pair ``first``) after the ``at`` values and ``odds`` odd
    ones already there; returns the new counts."""
    k, n = block.shape
    bits = block.view(np.uint32)
    for i in range(n):
        head = heads[first + i]
        head[0] = at
        for w in range(words):
            head[1 + w] = 0
        for s in range(k):
            b = bits[s, i]
            if b == 0:
                continue
            head[1 + s // 64] |= U(1) << U(s % 64)
            if s < narrow:
                q = _code(block[s, i], scale[s])
                if q == ODD:
                    odd_at[odds], odd[odds] = (first + i) * k + s, block[s, i]
                    odds += 1
                values[at] = q
                at += 1
            else:
                values[at], values[at + 1] = b & 0xFFFF, b >> 16
                at += 2
    return at, odds


@njit
def gather(heads, values, odd_at, odd, scale, narrow, pairs, want, column, out):
    """The wanted skims (bits of ``want``) of each zone pair, into row ``column[skim]`` of ``out`` (zeros before)."""
    n, k, words, touched = len(pairs), len(scale), heads.shape[1] - 1, 0
    small_bits = np.zeros(words, np.uint64)  # which skims have two-byte values
    for s in range(narrow):
        small_bits[s // 64] |= U(1) << U(s % 64)
    bits = np.zeros(1, np.uint32)
    number = bits.view(np.float32)  # the same four bytes as a number
    for i in range(n):
        # touch the data of a zone pair a little further on, so it's on its way from memory when its turn comes
        if i + 2 * AHEAD < n:
            touched += np.int64(heads[pairs[i + 2 * AHEAD], 0])
        if i + AHEAD < n:
            touched += np.int64(values[heads[pairs[i + AHEAD], 0]])
        head = heads[pairs[i]]
        at = head[0]
        for w in range(words):
            small = head[1 + w] & small_bits[w]
            left = small & want[w]
            while left != U(0):
                below = (left & (~left + U(1))) - U(1)  # the bits under the lowest one set
                left &= left - U(1)
                s = w * 64 + np.int64(_ones(below))
                q = values[at + _ones(small & below)]
                if q == ODD:
                    out[column[s], i] = odd[np.searchsorted(odd_at, U(pairs[i] * k + s))]
                else:
                    out[column[s], i] = np.float32(q) / scale[s]
            at += _ones(small)
        for w in range(narrow // 64, words):
            wide = head[1 + w] & ~small_bits[w]
            left = wide & want[w]
            while left != U(0):
                below = (left & (~left + U(1))) - U(1)
                left &= left - U(1)
                p = at + U(2) * _ones(wide & below)
                bits[0] = np.uint32(values[p]) | (np.uint32(values[p + U(1)]) << np.uint32(16))
                out[column[w * 64 + np.int64(_ones(below))], i] = number[0]
            at += U(2) * _ones(wide)
    return touched  # (so that the reads above aren't left out as unused)
