# Message

`Message` is one turn of a conversation, `Tool` is a tool definition declared to the model, and `ToolCall` is one tool call issued by the model. All three are `TypedDict`s and are plain dicts at runtime.

```python
class FunctionCall(TypedDict, total=False):
    name: str
    arguments: Union[str, Dict[str, Any]]

class ToolCall(TypedDict, total=False):
    id: str
    type: Literal['function']
    function: FunctionCall

class FunctionSpec(TypedDict, total=False):
    name: str
    description: str
    parameters: Union[str, Dict[str, Any]]

class Tool(TypedDict, total=False):
    type: Literal['function']
    function: FunctionSpec

class Message(TypedDict, total=False):
    role: Literal['system', 'user', 'assistant', 'tool']
    type: str
    content: Union[str, List[Dict[str, str]]]
    tool_calls: List[ToolCall]
    tool_call_id: str
    reasoning_content: str
```

## Message

| Field | Meaning |
|---|---|
| `role` | `system` / `user` / `assistant` / `tool`. `tool` is a tool call result, returned to the model like a user message |
| `content` | The body. With multimodal content, use the placeholders `<image>`, `<video>`, `<audio>`; the original media go in `images` / `videos` / `audios` of the `Trajectory`, and the template aligns them in placeholder order |
| `tool_calls` | The list of tool calls issued by an assistant message |
| `tool_call_id` | The `ToolCall.id` that a `tool` message corresponds to |
| `reasoning_content` | The thinking segment of a reasoning model, stored separately from `content` |

```python
{'role': 'system', 'content': 'You are a helpful assistant.'}
{'role': 'user', 'content': 'What is the weather of Beijing today?'}
{'role': 'assistant', 'content': 'I need to call the weather api.',
 'tool_calls': [{'type': 'function', 'function': {'name': 'weather', 'arguments': {'city': 'Beijing'}}}]}
{'role': 'tool', 'content': 'Sunny', 'tool_call_id': 'call_1'}
```

## ToolCall

Aligned with the OpenAI chat-completion protocol: the outer layer is `{type: 'function', function: {...}}`, `function.name` is the tool name, and `function.arguments` is a dict when rendered by the chat template. A JSON string is also accepted when dispatching to a tool.

## Tool

Tools declared to the model, in the OpenAI shape: `{'type': 'function', 'function': {'name', 'description', 'parameters'}}`, where `parameters` is a JSON Schema.
