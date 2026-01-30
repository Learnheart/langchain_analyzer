# Tool Execution Flow

## TL;DR

Tool execution qua `run()`/`arun()` methods: Parse input → Validate với Pydantic → Convert to args/kwargs → Execute `_run()` → Format output → Return ToolMessage. Callbacks fired at start/end. Error handling qua `handle_tool_error` flag.

---

## Execution Pipeline

```mermaid
sequenceDiagram
    participant Agent
    participant Tool as BaseTool
    participant Callback as CallbackManager
    participant Impl as _run()

    Agent->>Tool: run(tool_input)
    Tool->>Tool: _parse_input(tool_input)
    Tool->>Tool: Validate with Pydantic
    Tool->>Tool: _to_args_and_kwargs()
    Tool->>Callback: on_tool_start()
    Tool->>Impl: _run(*args, **kwargs)

    alt Success
        Impl-->>Tool: result
        Tool->>Tool: _format_output()
        Tool->>Callback: on_tool_end()
        Tool-->>Agent: ToolMessage(status="success")
    else ToolException
        Impl-->>Tool: ToolException
        Tool->>Tool: _handle_tool_error()
        Tool->>Callback: on_tool_end()
        Tool-->>Agent: ToolMessage(status="error")
    end
```

---

## Entry Points

### invoke() - Runnable Interface

```python
# libs/core/langchain_core/tools/base.py:635-642

def invoke(
    self,
    input: str | dict | ToolCall,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> Any:
    """Runnable interface entry point."""
    tool_call_id, config = self._prep_run_args(input, config, **kwargs)
    return self.run(input, config=config, tool_call_id=tool_call_id, **kwargs)
```

### run() - Main Execution

```python
# libs/core/langchain_core/tools/base.py:877-1003

def run(
    self,
    tool_input: str | dict[str, Any],
    verbose: bool | None = None,
    start_color: str | None = "green",
    color: str | None = "green",
    callbacks: Callbacks = None,
    *,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    run_name: str | None = None,
    run_id: UUID | None = None,
    config: RunnableConfig | None = None,
    tool_call_id: str | None = None,
    **kwargs: Any,
) -> Any:
    """Execute tool with full callback and error handling."""
```

---

## Step-by-Step Execution

### Step 1: Parse Input

```python
# libs/core/langchain_core/tools/base.py:656-775

def _parse_input(
    self,
    tool_input: str | dict[str, Any] | ToolCall,
    tool_call_id: str | None = None,
) -> tuple[str | dict[str, Any], str | None]:
    """Parse and validate input."""

    # Handle ToolCall input
    if isinstance(tool_input, dict) and tool_input.get("type") == "tool_call":
        tool_call_id = tool_input.get("id")
        tool_input = tool_input.get("args", {})

    # Get schema
    input_args = self.args_schema
    if input_args is None:
        return tool_input, tool_call_id

    # String input handling
    if isinstance(tool_input, str):
        if input_args is not None:
            key_ = next(iter(input_args.model_fields.keys()))
            input_args.model_validate({key_: tool_input})
        return tool_input, tool_call_id

    # Dict input - validate with Pydantic
    if issubclass(input_args, BaseModel):
        result = input_args.model_validate(tool_input)
        result_dict = result.model_dump()

        # Inject tool_call_id if needed
        if tool_call_id and _has_injected_tool_call_id(input_args):
            for field_name in input_args.model_fields:
                if _is_tool_call_id_type(input_args.model_fields[field_name].annotation):
                    result_dict[field_name] = tool_call_id

        return result_dict, tool_call_id

    return tool_input, tool_call_id
```

### Step 2: Convert to Args/Kwargs

```python
# libs/core/langchain_core/tools/base.py:838-875

def _to_args_and_kwargs(
    self,
    tool_input: str | dict,
) -> tuple[tuple, dict]:
    """Convert input to function arguments."""

    tool_input = tool_input if isinstance(tool_input, dict) else {tool_input}

    if self.args_schema is not None:
        # Validate and get dict
        if isinstance(tool_input, str):
            return (tool_input,), {}
        return (), tool_input
    else:
        # No schema - single positional arg
        if isinstance(tool_input, str):
            return (tool_input,), {}
        return (), tool_input
```

### Step 3: Execute with Callbacks

```python
# libs/core/langchain_core/tools/base.py:941-1000

# Configure callback manager
callback_manager = CallbackManager.configure(
    callbacks,
    self.callbacks,
    self.verbose or verbose,
    tags,
    self.tags,
    metadata,
    self.metadata,
)

# Filter injected args from callback input
filtered_tool_input = _filter_injected_args(tool_input, self.args_schema)

# Fire on_tool_start
run_manager = callback_manager.on_tool_start(
    self._serialized,
    filtered_tool_input if isinstance(filtered_tool_input, str) else str(filtered_tool_input),
    color=start_color,
    name=run_name,
    run_id=run_id,
)

# Execute
try:
    response = context.run(self._run, *tool_args, **tool_kwargs)
except (ValidationError, ValidationErrorV1) as e:
    if not self.handle_validation_error:
        error_to_raise = e
    else:
        content = _handle_validation_error(e, flag=self.handle_validation_error)
        status = "error"
except ToolException as e:
    if not self.handle_tool_error:
        error_to_raise = e
    else:
        content = _handle_tool_error(e, flag=self.handle_tool_error)
        status = "error"
```

### Step 4: Format Output

```python
# libs/core/langchain_core/tools/base.py:1250-1279

def _format_output(
    self,
    content: Any,
    tool_call_id: str | None,
    status: str,
) -> Any:
    """Format tool output to ToolMessage or raw content."""

    if self.response_format == "content_and_artifact":
        # Expect (content, artifact) tuple
        if isinstance(content, tuple) and len(content) == 2:
            content, artifact = content
        else:
            artifact = None

        if tool_call_id:
            return ToolMessage(
                content=content,
                artifact=artifact,
                tool_call_id=tool_call_id,
                name=self.name,
                status=status,
            )
        return content

    # Default: content only
    if tool_call_id:
        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=self.name,
            status=status,
        )
    return content
```

---

## ToolMessage Structure

```python
# libs/core/langchain_core/messages/tool.py:26-65

class ToolMessage(BaseMessage):
    """Message containing tool execution result."""

    tool_call_id: str
    """ID matching the original tool call."""

    content: str | list[ContentBlock]
    """Result content."""

    artifact: Any = None
    """Full artifact if content is summary."""

    status: Literal["success", "error"] = "success"
    """Execution status."""

    name: str | None = None
    """Tool name."""
```

---

## Async Execution

```python
# libs/core/langchain_core/tools/base.py:1005-1134

async def arun(
    self,
    tool_input: str | dict[str, Any],
    ...
) -> Any:
    """Async version of run()."""

    # Same flow as sync but with:
    # - AsyncCallbackManager
    # - await self._arun(*args, **kwargs)
    # - await context.run(...)
```

---

## File References

| Component | File Path |
|-----------|-----------|
| run() method | `libs/core/langchain_core/tools/base.py:877-1003` |
| arun() method | `libs/core/langchain_core/tools/base.py:1005-1134` |
| _parse_input | `libs/core/langchain_core/tools/base.py:656-775` |
| _format_output | `libs/core/langchain_core/tools/base.py:1250-1279` |
| ToolMessage | `libs/core/langchain_core/messages/tool.py` |

---

## Key Takeaways

1. **Runnable Interface**: Tools implement `invoke()`/`ainvoke()` like all Runnables

2. **Automatic Validation**: Pydantic validates input before execution

3. **Callback Integration**: `on_tool_start()` and `on_tool_end()` for tracing

4. **ToolMessage Output**: Includes `tool_call_id` for matching với original call

5. **Error as Status**: Errors set `status="error"` instead of raising if handled
