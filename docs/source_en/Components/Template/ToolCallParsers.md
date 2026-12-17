# Tool-call parsers

When a model emits tool calls as text, the template parses them into OpenAI-format `tool_calls` with `ToolCallParser`. There is one parser per output format, and `ToolCallRegistry` detects them in a fixed order.

## ToolCallParser interface

```python
from twinkle.template.tools import ToolCallParser

class ToolCallParser(ABC):
    name: str = ''

    def detect(self, text: str) -> bool: ...
        # whether the text uses this format
    def parse(self, text: str) -> List[Dict[str, Any]]: ...
        # extracts OpenAI-format tool_calls: [{'type': 'function', 'function': {'name', 'arguments'}}]
    def clean(self, text: str) -> str: ...
        # removes the markers and keeps only the content
    def parse_errors(self, text: str) -> List[str]: ...
        # error description when this format is detected but parsing fails, used to feed the format error back to the model
    def extract_tool_result(self, text: str) -> Optional[str]: ...
        # when text is a tool result message of this protocol, strips the protocol prefix and returns the content; only overridden by protocols such as Cline that carry their own result framing
```

## ToolCallRegistry

```python
from twinkle.template.tools import ToolCallRegistry

parser = ToolCallRegistry.detect_first(completion_text)   # returns the first parser whose detect hits, in registration order
if parser:
    tool_calls = parser.parse(completion_text)
    content = parser.clean(completion_text)
```

`register(parser)` deduplicates by name and then appends; `parsers()` lists all current parsers. Importing `twinkle.template.tools` registers them in the following order, with the more specific markers first, so that when markers of several formats overlap the more specific parser wins:

1. `HermesQwenParser`
2. `ClineParser`
3. `VCPParser`
4. `ReActParser`
5. `BracketDslParser`: has no marker at all, and can only claim text that none of the preceding parsers matched

Entry points on the template: `template.parse_tool_call(text)`, `clean_tool_call(text)`, `tool_call_errors(text)`; `tool_call_stop` is the stop string available for that format (for example the closing tag of DSML), and is `None` when undefined.

## Built-in parsers

| Parser | Format |
|---|---|
| `HermesQwenParser` | Hermes / Qwen-style XML tool-call blocks, JSON arguments |
| `ClineParser` | Cline's XML structured arguments; also recognizes its tool result messages |
| `VCPParser` | Visual Code Protocol |
| `ReActParser` | `Thought / Action / Action Input / Observation` text format |
| `BracketDslParser` | ToolACE-style Python call list, e.g. `[Text Analysis(text="great service"), UserID(username="alex")]`; function names may contain spaces, dots and hyphens, and arguments are read as Python literals, kept as raw text when they are not literals |
