# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single physical copy of the backend-call exemption list, shared unchanged by all static checks.
Entries are (module_relpath under twinkle_cs/server/src/twinkle_server, innermost enclosing function);
exempted calls are either already inside a ``call_backend`` boundary or explicitly accepted bypasses of it."""
from __future__ import annotations

# (module_relpath under twinkle_cs/server/src/twinkle_server, innermost enclosing function name)
BACKEND_CALL_EXEMPTIONS: frozenset[tuple[str, str]] = frozenset({
    ('sampler/twinkle_handlers.py', '_submit_group'),
    ('sampler/twinkle_handlers.py', '_stream_queue'),
    ('sampler/twinkle_handlers.py', '_stream_generation'),
})
