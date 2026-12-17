# Copyright (c) ModelScope Contributors. All rights reserved.
"""List a workspace from inside the environment; file bodies are byte-exact with trailing-newline counts stated."""
from typing import Callable, Optional, Sequence, Tuple

# Written to stdout in one write: the caller reads the whole stream, and a partial
# line would read as a truncated file body.
_SNAPSHOT_SCRIPT = '''
import os, sys
root, max_files, per_file, budget, skip = {root!r}, {max_files}, {per_file}, {budget}, {skip!r}
rows = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in skip]
    for name in sorted(filenames):
        path = os.path.join(dirpath, name)
        try:
            rows.append((os.path.relpath(path, root), os.path.getsize(path), path))
        except OSError:
            pass
rows.sort()
rows = rows[:max_files]
lines = ['%s %d' % (rel, size) for rel, size, _ in rows]
for rel, _, path in rows:
    if budget <= 0:
        break
    try:
        with open(path, encoding='utf-8') as handle:
            text = handle.read(per_file + 1)
    except (OSError, UnicodeDecodeError):
        continue  # binary or unreadable: the listing already names it
    if '\\x00' in text:
        continue
    body = text[:per_file]
    budget -= len(body)
    trailing = len(body) - len(body.rstrip('\\n'))
    if len(text) > len(body):
        suffix = ' (first %d bytes)' % per_file
    elif trailing == 0:
        suffix = ' (no newline at end)'
    else:
        suffix = ' (ends with %d newline character(s))' % trailing
    # One trailing newline is dropped because the join puts it back. What must not
    # happen is stripping them all: the header states the count, and a body shown
    # shorter than the size column contradicts it.
    lines += ['', '--- %s%s ---' % (rel, suffix), body[:-1] if body.endswith('\\n') else body]
sys.stdout.write('\\n'.join(lines).strip())
'''


def list_workspace(root: Optional[str], run_python: Callable[[str], Tuple[int, str]], *, max_files: int, per_file: int,
                   budget: int, skip: Sequence[str]) -> Tuple[str, str]:
    """The workspace ``root`` as ``(listing, error)``; both empty when there is none.

    Args:
        root: the directory to look inside; falsy for an environment that keeps none.
        run_python: ``source -> (exit_code, output)``, running the script next to ``root``.
        max_files: how many files to name, shortest path first.
        per_file: how many bytes of each file body to show.
        budget: total bytes of file bodies, across all of them.
        skip: directory names not to walk into.

    Returns:
        ``(listing, error)``; a failed listing is reported via error, never as "empty".
    """
    if not root:
        return '', ''
    exit_code, output = run_python(
        _SNAPSHOT_SCRIPT.format(root=root, max_files=max_files, per_file=per_file, budget=budget, skip=tuple(skip)))
    if exit_code != 0:
        # Reported, not raised: the caller rejects the episode on an error string,
        # and a listing that failed says nothing about the episode.
        return '', f'could not list {root}: {output}'
    return output.strip(), ''
