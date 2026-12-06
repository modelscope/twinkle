# Copyright (c) ModelScope Contributors. All rights reserved.
"""Single physical copy of the backend-call exemption list, shared unchanged by all static checks.
Entries are (module_relpath under twinkle_cs/server/src/twinkle_server, innermost enclosing function);
exempted calls bridge process boundaries under their own dedicated timeouts instead of call_backend."""
from __future__ import annotations

# (module_relpath under twinkle_cs/server/src/twinkle_server, innermost enclosing function name)
BACKEND_CALL_EXEMPTIONS: frozenset[tuple[str, str]] = frozenset({
    ('sampler/twinkle_handlers.py', '_submit_group'),
    ('sampler/twinkle_handlers.py', '_stream_queue'),
    ('sampler/twinkle_handlers.py', '_stream_generation'),
})
