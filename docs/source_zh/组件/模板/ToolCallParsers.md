
# 工具调用解析器

模型以文本形式输出工具调用时，模板用 `ToolCallParser` 把它解析成 OpenAI 格式的 `tool_calls`。每种输出格式一个解析器，`ToolCallRegistry` 按固定顺序检测。

## ToolCallParser 接口

```python
from twinkle.template.tools import ToolCallParser

class ToolCallParser(ABC):
    name: str = ''

    def detect(self, text: str) -> bool: ...
        # 文本是否用了这种格式
    def parse(self, text: str) -> List[Dict[str, Any]]: ...
        # 提取 OpenAI 格式的 tool_calls：[{'type': 'function', 'function': {'name', 'arguments'}}]
    def clean(self, text: str) -> str: ...
        # 去掉标记，只留正文
    def parse_errors(self, text: str) -> List[str]: ...
        # 检测到本格式但解析失败时的错误说明，用于把格式错误反馈给模型
    def extract_tool_result(self, text: str) -> Optional[str]: ...
        # text 是本协议的工具结果消息时，去掉协议前缀返回正文；只有 Cline 等自带结果框架的协议覆盖
```

## ToolCallRegistry

```python
from twinkle.template.tools import ToolCallRegistry

parser = ToolCallRegistry.detect_first(completion_text)   # 按注册顺序返回第一个 detect 命中的解析器
if parser:
    tool_calls = parser.parse(completion_text)
    content = parser.clean(completion_text)
```

`register(parser)` 按名称去重后追加；`parsers()` 列出当前全部解析器。导入 `twinkle.template.tools` 时按下列顺序注册，标记越具体越靠前，这样多种格式标记重叠时由更具体的解析器胜出：

1. `HermesQwenParser`
2. `ClineParser`
3. `VCPParser`
4. `ReActParser`
5. `BracketDslParser`：没有任何标记，只能认领前面都没有命中的文本

模板上的入口：`template.parse_tool_call(text)`、`clean_tool_call(text)`、`tool_call_errors(text)`；`tool_call_stop` 是该格式可用的停止串（如 DSML 的闭合标记），未定义为 `None`。

## 内置解析器

| 解析器 | 格式 |
|---|---|
| `HermesQwenParser` | Hermes / Qwen 风格的 XML 工具调用块，JSON 参数 |
| `ClineParser` | Cline 的 XML 结构化参数，并识别其工具结果消息 |
| `VCPParser` | Visual Code Protocol |
| `ReActParser` | `Thought / Action / Action Input / Observation` 文本格式 |
| `BracketDslParser` | ToolACE 风格的 Python 调用列表，如 `[Text Analysis(text="great service"), UserID(username="alex")]`；函数名可含空格、点与短横线，参数按 Python 字面量读取，不是字面量时保留原文 |
