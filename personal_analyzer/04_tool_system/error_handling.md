# Error Handling trong Tool System

## TL;DR

Tool errors handled qua `handle_tool_error` và `handle_validation_error` flags. Errors có thể convert to `ToolMessage(status="error")` thay vì raise exception. Middleware layer (`ToolRetryMiddleware`) cung cấp automatic retry với exponential backoff.

---

## Error Types

### ToolException

```python
# libs/core/langchain_core/tools/base.py:390-397

class ToolException(Exception):
    """Exception to signal tool errors without stopping agent.

    Raise this to return error message to agent for retry,
    instead of crashing the entire execution.
    """
```

**Usage:**

```python
from langchain_core.tools import tool, ToolException

@tool
def risky_operation(data: str) -> str:
    """Perform operation that might fail."""
    try:
        result = external_api.call(data)
        return result
    except APIError as e:
        # Convert to ToolException for graceful handling
        raise ToolException(f"API failed: {e}")
```

### ValidationError

Pydantic validation errors khi input không match schema.

---

## Error Handling Flags

### handle_tool_error

```python
# libs/core/langchain_core/tools/base.py:499-500

handle_tool_error: bool | str | Callable[[ToolException], str] = False
```

| Value | Behavior |
|-------|----------|
| `False` | Re-raise exception (default) |
| `True` | Return generic error message |
| `str` | Return custom error message |
| `Callable` | Custom error formatting function |

**Example:**

```python
from langchain_core.tools import tool, ToolException

@tool(handle_tool_error=True)
def search(query: str) -> str:
    """Search with error handling."""
    raise ToolException("Search service unavailable")
    # Returns: "Search service unavailable" as content

@tool(handle_tool_error="Please try a different query")
def search_custom(query: str) -> str:
    """Search with custom error."""
    raise ToolException("Failed")
    # Returns: "Please try a different query"

@tool(handle_tool_error=lambda e: f"Error: {e}. Suggest alternatives.")
def search_callable(query: str) -> str:
    """Search with callable handler."""
    raise ToolException("Not found")
    # Returns: "Error: Not found. Suggest alternatives."
```

### handle_validation_error

```python
# libs/core/langchain_core/tools/base.py:502-505

handle_validation_error: bool | str | Callable[[ValidationError], str] = False
```

Same pattern as `handle_tool_error` but for Pydantic validation failures.

---

## Error Handler Implementation

```python
# libs/core/langchain_core/tools/base.py:1149-1210

def _handle_tool_error(
    e: ToolException,
    *,
    flag: bool | str | Callable[[ToolException], str],
) -> str:
    """Format tool error as string."""
    if isinstance(flag, bool) and flag:
        return f"Tool execution error: {e}"
    elif isinstance(flag, str):
        return flag
    elif callable(flag):
        return flag(e)
    else:
        raise ValueError(f"Invalid handle_tool_error value: {flag}")

def _handle_validation_error(
    e: ValidationError,
    *,
    flag: bool | str | Callable[[ValidationError], str],
) -> str:
    """Format validation error as string."""
    if isinstance(flag, bool) and flag:
        return f"Tool input validation error: {e}"
    elif isinstance(flag, str):
        return flag
    elif callable(flag):
        return flag(e)
    else:
        raise ValueError(f"Invalid handle_validation_error value: {flag}")
```

---

## Error Flow in Execution

```python
# libs/core/langchain_core/tools/base.py:983-1000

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
except (Exception, KeyboardInterrupt) as e:
    # Other exceptions always re-raised
    error_to_raise = e

# After try/except
if error_to_raise:
    run_manager.on_tool_error(error_to_raise)
    raise error_to_raise

# No error - format output
return self._format_output(content, tool_call_id, status)
```

---

## ToolRetryMiddleware

Automatic retry với exponential backoff:

```python
# libs/langchain_v1/langchain/agents/middleware/tool_retry.py:30-206

class ToolRetryMiddleware:
    """Middleware for automatic tool call retries."""

    max_retries: int = 2
    tools: list[BaseTool | str] | None = None  # Apply to specific tools
    retry_on: tuple[type[Exception], ...] | Callable = (Exception,)
    on_failure: Literal["error", "continue"] | Callable = "error"
    backoff_factor: float = 2.0
    initial_delay: float = 1.0
    max_delay: float = 60.0
    jitter: bool = True  # ±25% randomization
```

### Retry Configuration

```python
from langchain.agents.middleware import ToolRetryMiddleware

middleware = ToolRetryMiddleware(
    max_retries=3,
    tools=["search", "api_call"],  # Only these tools
    retry_on=(ConnectionError, TimeoutError),  # Only these errors
    on_failure="continue",  # Return error message instead of raising
    backoff_factor=2.0,  # 1s, 2s, 4s delays
    initial_delay=1.0,
    max_delay=30.0,
    jitter=True,
)
```

### Backoff Calculation

```python
# libs/langchain_v1/langchain/agents/middleware/_retry.py:85-123

def calculate_delay(
    retry_number: int,
    backoff_factor: float,
    initial_delay: float,
    max_delay: float,
    jitter: bool,
) -> float:
    """Calculate delay with exponential backoff."""
    delay = initial_delay * (backoff_factor ** retry_number)
    delay = min(delay, max_delay)

    if jitter:
        # Add ±25% randomization
        jitter_range = delay * 0.25
        delay += random.uniform(-jitter_range, jitter_range)

    return max(0, delay)
```

### Retry Flow

```mermaid
graph TD
    START[Tool Call] --> TRY[Try Execute]
    TRY --> SUCCESS{Success?}
    SUCCESS -->|Yes| RETURN[Return Result]
    SUCCESS -->|No| CHECK{Should Retry?}
    CHECK -->|No| FAIL[Handle Failure]
    CHECK -->|Yes| RETRY{Retries Left?}
    RETRY -->|Yes| DELAY[Calculate Delay]
    DELAY --> WAIT[Sleep]
    WAIT --> TRY
    RETRY -->|No| FAIL
    FAIL --> RAISE{on_failure}
    RAISE -->|"error"| EXCEPTION[Raise Exception]
    RAISE -->|"continue"| MSG[Return ToolMessage<br/>status=error]
```

---

## Best Practices

### 1. Use ToolException for Recoverable Errors

```python
@tool(handle_tool_error=True)
def api_call(endpoint: str) -> str:
    """Call external API."""
    try:
        response = requests.get(endpoint, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.Timeout:
        raise ToolException("API timeout - try again")
    except requests.HTTPError as e:
        raise ToolException(f"API error {e.response.status_code}")
```

### 2. Provide Helpful Error Messages

```python
@tool(handle_tool_error=lambda e: f"""
Tool failed: {e}

Suggestions:
- Check if the input is valid
- Try a simpler query
- Wait and retry
""")
def complex_operation(data: str) -> str:
    ...
```

### 3. Validate Input Gracefully

```python
@tool(handle_validation_error="Invalid input format. Expected JSON string.")
def process_json(data: str) -> str:
    """Process JSON data."""
    ...
```

---

## File References

| Component | File Path |
|-----------|-----------|
| ToolException | `libs/core/langchain_core/tools/base.py:390-397` |
| Error handlers | `libs/core/langchain_core/tools/base.py:1149-1210` |
| Error execution flow | `libs/core/langchain_core/tools/base.py:983-1000` |
| ToolRetryMiddleware | `libs/langchain_v1/langchain/agents/middleware/tool_retry.py` |
| Backoff calculation | `libs/langchain_v1/langchain/agents/middleware/_retry.py` |

---

## Key Takeaways

1. **ToolException**: Raise for recoverable errors that agent can handle

2. **Error Flags**: `handle_tool_error` và `handle_validation_error` control behavior

3. **Error as Content**: Errors become `ToolMessage(status="error")` when handled

4. **Retry Middleware**: Automatic retry với exponential backoff và jitter

5. **on_failure Options**: "error" (raise), "continue" (return message), or custom callable
