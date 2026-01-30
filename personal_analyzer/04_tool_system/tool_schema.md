# Tool Schema Definition

## TL;DR

LangChain định nghĩa tools qua 3 cách: **BaseTool** class (full control), **@tool** decorator (simple), và **StructuredTool.from_function()** (schema inference). Schema được tạo tự động từ function signature và docstrings dùng Pydantic.

---

## Tool Class Hierarchy

```mermaid
classDiagram
    class RunnableSerializable {
        +invoke()
        +ainvoke()
    }

    class BaseTool {
        +name: str
        +description: str
        +args_schema: BaseModel
        +return_direct: bool
        +run()
        +arun()
        -_run()
        -_arun()
    }

    class Tool {
        +func: Callable
        +coroutine: Callable
    }

    class StructuredTool {
        +func: Callable
        +coroutine: Callable
        +from_function()
    }

    RunnableSerializable <|-- BaseTool
    BaseTool <|-- Tool
    BaseTool <|-- StructuredTool
```

---

## Method 1: BaseTool Class

```python
# libs/core/langchain_core/tools/base.py:405-600

class BaseTool(RunnableSerializable[str | dict | ToolCall, Any], ABC):
    """Abstract base class for tools."""

    name: str
    """Unique identifier for the tool."""

    description: str
    """Description used by LLM to decide when to use tool."""

    args_schema: type[BaseModel] | None = None
    """Pydantic model defining input arguments."""

    return_direct: bool = False
    """If True, stop agent loop after this tool returns."""

    handle_tool_error: bool | str | Callable = False
    """How to handle ToolException."""

    handle_validation_error: bool | str | Callable = False
    """How to handle validation errors."""

    response_format: Literal["content", "content_and_artifact"] = "content"
    """Output format specification."""

    @abstractmethod
    def _run(self, *args, **kwargs) -> Any:
        """Sync implementation - must override."""

    async def _arun(self, *args, **kwargs) -> Any:
        """Async implementation - optional override."""
        return await run_in_executor(None, self._run, *args, **kwargs)
```

**Custom Tool Example:**

```python
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="Search query")
    max_results: int = Field(default=10, description="Max results")

class SearchTool(BaseTool):
    name = "search"
    description = "Search the web for information"
    args_schema = SearchInput

    def _run(self, query: str, max_results: int = 10) -> str:
        # Implementation
        return f"Results for {query}"

    async def _arun(self, query: str, max_results: int = 10) -> str:
        return self._run(query, max_results)
```

---

## Method 2: @tool Decorator

```python
# libs/core/langchain_core/tools/convert.py:76-390

def tool(
    *args: str | Callable | Runnable,
    return_direct: bool = False,
    args_schema: type | None = None,
    infer_schema: bool = True,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = False,
) -> Callable | BaseTool:
    """Convert function to tool."""
```

**Simple Usage:**

```python
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Search the web for information.

    Args:
        query: The search query string
    """
    return f"Results for {query}"

# Creates StructuredTool with:
# - name = "search"
# - description from docstring
# - args_schema inferred from signature
```

**With Custom Name:**

```python
@tool("web_search")
def search(query: str) -> str:
    """Search the web."""
    return f"Results for {query}"
```

**With Parameters:**

```python
@tool(
    return_direct=True,
    parse_docstring=True,
    response_format="content_and_artifact",
)
def search(query: str) -> tuple[str, list[dict]]:
    """Search and return results with artifacts."""
    results = [{"url": "...", "title": "..."}]
    return f"Found {len(results)} results", results
```

---

## Method 3: StructuredTool.from_function()

```python
# libs/core/langchain_core/tools/structured.py:133-252

@classmethod
def from_function(
    cls,
    func: Callable | None = None,
    coroutine: Callable | None = None,
    name: str | None = None,
    description: str | None = None,
    return_direct: bool = False,
    args_schema: type[BaseModel] | None = None,
    infer_schema: bool = True,
    **kwargs,
) -> "StructuredTool":
    """Create tool from function with schema inference."""
```

**Example:**

```python
from langchain_core.tools import StructuredTool

def multiply(a: int, b: int) -> int:
    """Multiply two numbers.

    Args:
        a: First number
        b: Second number
    """
    return a * b

tool = StructuredTool.from_function(
    func=multiply,
    name="calculator",
    description="Multiply two numbers together",
)
```

---

## Schema Creation

### Automatic Schema Inference

```python
# libs/core/langchain_core/tools/base.py:289-387

def create_schema_from_function(
    model_name: str,
    func: Callable,
    *,
    filter_args: Sequence[str] = (),
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = False,
) -> type[BaseModel]:
    """Generate Pydantic model from function signature."""

    # Get function signature
    sig = inspect.signature(func)

    # Filter out special args
    filtered_args = FILTERED_ARGS + list(filter_args)
    # FILTERED_ARGS = ("run_manager", "callbacks")

    # Build field definitions
    fields = {}
    for param_name, param in sig.parameters.items():
        if param_name in filtered_args:
            continue

        # Get type annotation
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            annotation = Any

        # Get default value
        default = param.default
        if default is inspect.Parameter.empty:
            default = ...  # Required

        # Get description from docstring
        description = ""
        if parse_docstring:
            description = _get_arg_description(func, param_name)

        fields[param_name] = (annotation, Field(default=default, description=description))

    # Create Pydantic model
    return create_model(model_name, **fields)
```

### Docstring Parsing

```python
# Google-style docstrings supported

def search(query: str, max_results: int = 10) -> str:
    """Search the web for information.

    This function searches multiple sources.

    Args:
        query: The search query string to look for
        max_results: Maximum number of results to return

    Returns:
        Formatted search results as string
    """
```

Parsed to schema:
```python
class SearchInput(BaseModel):
    query: str = Field(..., description="The search query string to look for")
    max_results: int = Field(10, description="Maximum number of results to return")
```

---

## Injected Arguments

Arguments that are injected at runtime, not part of schema:

```python
# libs/core/langchain_core/tools/base.py:1366-1468

from langchain_core.tools import InjectedToolArg, InjectedToolCallId
from typing import Annotated

@tool
def my_tool(
    query: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """Tool with injected call ID."""
    return f"Processed {query} with call {tool_call_id}"

# tool_call_id NOT in schema - injected at runtime
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseTool | `libs/core/langchain_core/tools/base.py:405-600` |
| Tool (simple) | `libs/core/langchain_core/tools/simple.py` |
| StructuredTool | `libs/core/langchain_core/tools/structured.py` |
| @tool decorator | `libs/core/langchain_core/tools/convert.py:76-390` |
| Schema creation | `libs/core/langchain_core/tools/base.py:289-387` |

---

## Key Takeaways

1. **Three Ways to Define**: BaseTool class, @tool decorator, StructuredTool.from_function()

2. **Automatic Schema**: Function signature + docstrings → Pydantic model

3. **@tool is Simplest**: Just decorate function, get full-featured tool

4. **Injected Args**: Use `Annotated[T, InjectedToolArg]` for runtime-injected values

5. **return_direct**: Stops agent loop if True - useful for terminal actions
