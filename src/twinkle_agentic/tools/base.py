# Copyright (c) ModelScope Contributors. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Union

from twinkle.data_format import Tool as ToolInfo


@dataclass
class ToolExecutionResult:
    """The common result model for one tool or environment action."""
    observation: str = ''
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class Tool(ABC):

    @abstractmethod
    def __call__(self, tool_name: str, arguments: Dict[str, Any]) -> Union[str, ToolExecutionResult]:
        raise NotImplementedError

    @abstractmethod
    def tool_info(self) -> ToolInfo:
        raise NotImplementedError
