# Tools and ToolManager

The Tools module provides an abstract tool interface and a central tool dispatcher (`ToolManager`) for Agentic multi-turn rollouts. Tools follow the OpenAI function-calling schema and integrate with the LLM's tool-calling capability out of the box.

## Tool base class

```python
from abc import ABC, abstractmethod
from twinkle.data_format import Tool as ToolInfo

class Tool(ABC):

    @abstractmethod
    def __call__(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Run the tool and return the result as a string."""
        raise NotImplementedError

    @abstractmethod
    def tool_info(self) -> ToolInfo:
        """Return an OpenAI-compatible tool schema."""
        raise NotImplementedError
```

### Implement a custom tool

```python
from twinkle_agentic.tools.base import Tool

class SearchTool(Tool):

    def __call__(self, tool_name: str, arguments: dict) -> str:
        query = arguments.get('query', '')
        # Run the search logic
        return f'搜索结果：{query}'

    def tool_info(self):
        return {
            'type': 'function',
            'function': {
                'name': 'search',
                'description': '搜索网络信息。',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description': '搜索查询。',
                        },
                    },
                    'required': ['query'],
                },
            },
        }
```

## ToolManager

`ToolManager` is the registry and dispatcher for tools. It parses tool calls from the LLM's structured output and routes them to the right tool implementation.

```python
from twinkle_agentic.tools.tool_manager import ToolManager

# Initialize with a list of Tool instances
manager = ToolManager([search_tool, calculator_tool])

# Or initialize with a dict
manager = ToolManager({'search': search_tool, 'calc': calculator_tool})

# Or register dynamically
manager = ToolManager()
manager.register(search_tool)
manager.register(calculator_tool)
```

### Core methods

| Method | Description |
|------|------|
| `register(tool)` | Register a tool (the name is extracted from `tool_info()`). |
| `unregister(name)` | Remove a tool by name. |
| `names()` | List the names of all registered tools. |
| `copy()` | Create a shallow copy of the manager. |
| `tool_infos()` | Return the list of all tool schemas (for API requests). |
| `__call__(tool_call)` | Dispatch a tool call and return the result string. |
| `call_many(tool_calls)` | Run a batch in input order; `EnvTool`s bound to the same `Env` session (same `tool.session`) are merged into one `Env.step_batch`, and the rest are executed one by one in a thread pool. |

### Dispatch a tool call

`ToolManager` accepts OpenAI-format tool call dicts:

```python
tool_call = {
    'id': 'call_1',
    'type': 'function',
    'function': {
        'name': 'search',
        'arguments': '{"query": "Python 教程"}',
    },
}

result = manager(tool_call)
# result: '搜索结果：Python 教程'
```

**Error handling:** if the tool name is unknown, the arguments are invalid JSON, or the tool raises an exception, `ToolManager` returns a descriptive error string instead of raising, which keeps the rollout loop running.

### Integrate with a rollout

```python
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

rollout = MultiTurnRollout(
    sampler=sampler,
    template=template,
    tool_manager=manager,  # pass in the tool manager
    max_turns=6,
)
```

The rollout engine runs `manager.call_many(tool_calls)` on all tool calls the model generates in a turn; env tools of the same episode session are merged into one `Env.step_batch`, and the results are appended in input order as `{'role': 'tool', 'content': result}` messages. The token accounting module (`rollout/ledger.py`) records the spans and sets `labels=-100`.
