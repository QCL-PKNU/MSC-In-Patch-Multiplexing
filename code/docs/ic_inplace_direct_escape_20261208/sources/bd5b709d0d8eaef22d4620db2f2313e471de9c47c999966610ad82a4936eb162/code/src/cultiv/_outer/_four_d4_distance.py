"""Verified batches of short CSS logical errors for synthesis counterexamples.

This is a witness generator, not a lower-bound or completeness certificate.
"""

from collections import deque
import hashlib
import heapq
from pathlib import Path

from cultiv._construction import _common_interface as ci

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def nearby_errors(code, basis, support, minimum_distance, *, limit=128):
    """Verified local stabilizer deformations, including non-graphlike codes."""
    css = ci.css_masks(code)
    if css is None or basis not in ('X', 'Z') or limit < 1:
        raise ValueError('invalid CSS error family')
    if (len(set(support)) != len(support) or not ci.verify_logical_witness(code, basis, support)['ok']
            or not 0 < len(support) < minimum_distance):
        raise ValueError('seed is not a verified short logical error')
    idx, hx, hz = css
    same = hx if basis == 'X' else hz
    seed = sum(1 << idx[q] for q in support)
    found, queue = {seed}, [(seed.bit_count(), seed)]
    while queue and len(found) < limit:
        _, mask = heapq.heappop(queue)
        for stabilizer in same:
            if not mask & stabilizer:
                continue  # Avoid adding distant disconnected stabilizers.
            nxt = mask ^ stabilizer
            weight = nxt.bit_count()
            if nxt in found or not 0 < weight < minimum_distance:
                continue
            coordinates = [code.data[q] for q in ci._bits(nxt)]
            if not ci.verify_logical_witness(code, basis, coordinates)['ok']:
                raise ci.ToolError('stabilizer-deformed logical failed verification')
            found.add(nxt)
            heapq.heappush(queue, (weight, nxt))
            if len(found) >= limit:
                break
    return [[code.data[q] for q in ci._bits(mask)] for mask in sorted(found, key=lambda m: (m.bit_count(), m))]


def short_errors(code, basis, minimum_distance, *, limit=128):
    if basis not in ('X', 'Z') or minimum_distance < 1 or limit < 1:
        raise ValueError('invalid logical-error search parameters')
    css = ci.css_masks(code)
    if css is None:
        return []
    idx, hx, hz = css
    checks, same = (hz, hx) if basis == 'X' else (hx, hz)
    opposite = code.logical_z if basis == 'X' else code.logical_x
    logical = ci._pure_mask(opposite, idx, 'Z' if basis == 'X' else 'X')
    if logical is None:
        return []
    columns = [[] for _ in code.data]
    for j, check in enumerate(checks):
        for q in ci._bits(check):
            columns[q].append(j)
    if any(len(v) > 2 for v in columns):
        return []
    boundary = len(checks)
    adj = [[] for _ in range(boundary + 1)]
    for q, neighbours in enumerate(columns):
        a, b = (neighbours + [boundary, boundary])[:2]
        parity = (logical >> q) & 1
        adj[a].append((b, q, parity))
        if a != b:
            adj[b].append((a, q, parity))
    found = set()
    def add(mask):
        if not 0 < mask.bit_count() < minimum_distance or mask in found:
            return
        support = [code.data[q] for q in ci._bits(mask)]
        if not ci.verify_logical_witness(code, basis, support)['ok']:
            raise ci.ToolError('batched graph witness failed independent verification')
        found.add(mask)
    # Every root provides a potentially different short odd closed walk.
    # XOR cancels backtracking edges; the resulting support is reverified.
    for root in range(boundary + 1):
        start, target = (root, 0), (root, 1)
        seen = {start}
        queue = deque([(start, 0, 0)])
        while queue:
            node, length, mask = queue.popleft()
            if length + 1 >= minimum_distance:
                continue
            for neighbour, q, parity in adj[node[0]]:
                nxt = (neighbour, node[1] ^ parity)
                if nxt in seen:
                    continue
                seen.add(nxt)
                next_mask = mask ^ (1 << q)
                if nxt == target:
                    add(next_mask)
                    queue.clear()
                    break
                queue.append((nxt, length + 1, next_mask))
        if len(found) >= limit:
            break
    # Nearby representatives in the same logical coset can expose many
    # independent physical locations from a single solved candidate.
    for mask in sorted(found, key=lambda v: (v.bit_count(), v)):
        for stabilizer in same:
            add(mask ^ stabilizer)
            if len(found) >= limit:
                break
        if len(found) >= limit:
            break
    masks = sorted(found, key=lambda v: (v.bit_count(), v))[:limit]
    return [[code.data[q] for q in ci._bits(mask)] for mask in masks]
