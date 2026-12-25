# Copyright (c) ModelScope Contributors. All rights reserved.
"""Choose contiguous cuts without permuting any sample-aligned data."""


def adjacent_matches(rows):
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) and 'input_ids' in r for r in rows):
        return None
    tokens = []
    for row in rows:
        ids = row['input_ids']
        if hasattr(ids, 'tolist'):
            ids = ids.tolist()
        if not isinstance(ids, (list, tuple)) or not ids or not isinstance(ids[0], int):
            return None
        tokens.append(ids)
    return [
        next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
        for x, y in zip(tokens, tokens[1:])
    ]


def prefix_cuts(matches, sizes, fits):
    """Move a boundary only for a shorter common prefix, preserving both neighboring budgets."""
    ends = [0]
    for size in sizes:
        ends.append(ends[-1] + size)
    for i in range(1, len(sizes)):
        start, cut, stop = ends[i - 1:i + 2]
        best = cut
        for candidate in range(start + 1, stop):
            if matches[candidate - 1] >= matches[best - 1]:
                continue
            if fits(start, candidate) and fits(candidate, stop):
                best = candidate
        ends[i] = best
    return [slice(a, b) for a, b in zip(ends, ends[1:])]
