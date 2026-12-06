# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validate-then-dispatch backend selector; construction callbacks stay in the
app modules so lazy backend imports never pull torch/vllm/megatron on CPU-only hosts."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from twinkle_server.exceptions import ConfigError


class BackendSelector:
    """Validate a selector value against a permitted set, then dispatch construction.

    The mapping's insertion order defines the reported permitted set.
    """

    def __init__(self, field: str, builders: dict[str, Callable[[dict[str, Any]], Any]]) -> None:
        self.field = field
        self.builders = builders

    def validate(self, value: Any) -> str:
        """Pure validation; raises ``ConfigError`` (with field, value, allowed)
        on absent/empty/non-string/unknown values. No imports, no side effects."""
        if not isinstance(value, str) or value == '' or value not in self.builders:
            raise ConfigError(field=self.field, value=value, allowed=list(self.builders))
        return value

    def construct(self, value: str, ctor_kwargs: dict[str, Any]) -> Any:
        """Validate then build exactly the one backend bound to the matched value."""
        self.validate(value)
        return self.builders[value](ctor_kwargs)
