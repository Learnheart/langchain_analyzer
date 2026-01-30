# Coding Patterns đặc trưng

## TL;DR

LangChain có các coding patterns đặc trưng: **Lazy imports** (dynamic `__getattr__`), **Pydantic models** (data validation), **Async-first** (sync wraps async), **Serializable** (JSON serialization mixin).

---

## 1. Lazy Import Pattern

```python
# libs/core/langchain_core/language_models/__init__.py

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models.base import BaseLanguageModel

_dynamic_imports = {
    "BaseLanguageModel": "base",
    "BaseChatModel": "chat_models",
}

def __getattr__(attr_name: str) -> object:
    """Lazy load on first access."""
    module_name = _dynamic_imports.get(attr_name)
    if module_name is None:
        raise AttributeError(f"module has no attribute '{attr_name}'")

    from langchain_core._import_utils import import_attr
    result = import_attr(attr_name, module_name, __spec__.parent)
    globals()[attr_name] = result  # Cache
    return result
```

**Benefits**: Faster startup, avoid circular imports

---

## 2. Pydantic Model Pattern

```python
from pydantic import BaseModel, Field, ConfigDict

class BaseTool(BaseModel):
    """Tool with Pydantic validation."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    name: str = Field(description="Tool name")
    description: str = Field(description="Tool description")
    args_schema: type[BaseModel] | None = Field(default=None)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Name cannot be empty")
        return v.strip()
```

---

## 3. Async-First Pattern

```python
class BaseChatModel:
    def invoke(self, input, config=None, **kwargs):
        """Sync invoke wraps async."""
        return asyncio.run(self.ainvoke(input, config, **kwargs))

    async def ainvoke(self, input, config=None, **kwargs):
        """Primary async implementation."""
        # Actual implementation here
        ...

    # Or sync primary with async wrapper
    async def _agenerate(self, messages, **kwargs):
        return await run_in_executor(
            None,
            self._generate,
            messages,
            **kwargs,
        )
```

---

## 4. Serializable Mixin

```python
# libs/core/langchain_core/load/serializable.py

class Serializable(BaseModel, ABC):
    """Mixin for JSON serialization."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain", "schema"]

    @property
    def lc_id(self) -> list[str]:
        return [*self.get_lc_namespace(), self.__class__.__name__]

    def to_json(self) -> dict:
        return {
            "lc": 1,
            "type": "constructor",
            "id": self.lc_id,
            "kwargs": self._lc_kwargs(),
        }
```

---

## 5. Callback Injection Pattern

```python
def run(self, input, callbacks=None, **kwargs):
    """Inject callbacks into execution context."""
    callback_manager = CallbackManager.configure(
        callbacks,
        self.callbacks,
        self.verbose,
    )

    run_manager = callback_manager.on_chain_start(...)

    try:
        result = self._call(input, run_manager=run_manager)
        run_manager.on_chain_end(result)
        return result
    except Exception as e:
        run_manager.on_chain_error(e)
        raise
```

---

## 6. Config Merging Pattern

```python
from langchain_core.runnables import RunnableConfig, merge_configs

def invoke(self, input, config: RunnableConfig | None = None):
    # Merge instance config with call config
    config = merge_configs(
        self._config,  # Instance defaults
        config or {},  # Call-time overrides
    )

    # Extract values
    callbacks = config.get("callbacks", [])
    tags = config.get("tags", [])
    metadata = config.get("metadata", {})

    # Execute with merged config
    ...
```

---

## File References

| Pattern | File Path |
|---------|-----------|
| Lazy imports | `libs/core/langchain_core/language_models/__init__.py` |
| Pydantic models | `libs/core/langchain_core/tools/base.py` |
| Serializable | `libs/core/langchain_core/load/serializable.py` |
| Callback injection | `libs/core/langchain_core/callbacks/manager.py` |
| Config merging | `libs/core/langchain_core/runnables/config.py` |

---

## Key Takeaways

1. **Lazy Imports**: `__getattr__` for on-demand loading
2. **Pydantic**: Data validation, serialization built-in
3. **Async-First**: Primary implementation often async
4. **Serializable**: Standard JSON format for all components
5. **Config Merging**: Instance defaults + call-time overrides
