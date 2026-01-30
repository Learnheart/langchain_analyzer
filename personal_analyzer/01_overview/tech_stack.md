# Tech Stack và Thư Viện

## TL;DR

LangChain sử dụng modern Python stack với `uv` cho package management, `pydantic` cho data validation, `ruff` cho linting/formatting, và `pytest` cho testing. Core dependencies được giữ minimal để đảm bảo fast startup và compatibility. Async support built-in với standard library `asyncio`.

---

## Core Technology Stack

```mermaid
graph TB
    subgraph "Language & Runtime"
        PY[Python >=3.10]
    end

    subgraph "Package Management"
        UV[uv<br/>Fast package manager]
        PYPI[PyPI<br/>Distribution]
    end

    subgraph "Data Validation"
        PYD[pydantic v2<br/>Data models]
        TP[typing_extensions<br/>Extended types]
    end

    subgraph "Async & Concurrency"
        AIO[asyncio<br/>Built-in async]
        TEN[tenacity<br/>Retry logic]
    end

    subgraph "Serialization"
        JSON[json<br/>Standard]
        YAML[PyYAML<br/>Config files]
        JP[jsonpatch<br/>Incremental updates]
    end

    subgraph "Development Tools"
        RUFF[ruff<br/>Lint + Format]
        MYPY[mypy<br/>Type checking]
        PYTEST[pytest<br/>Testing]
    end

    subgraph "Observability"
        LS[langsmith<br/>Tracing]
    end

    PY --> UV
    PY --> PYD
    PY --> AIO

    UV --> PYPI
    PYD --> TP

    style PY fill:#3776ab,color:#fff
    style UV fill:#de5fe9,color:#fff
    style PYD fill:#e92063,color:#fff
```

---

## Chi Tiết Công Nghệ

### 1. Python Runtime

| Aspect | Specification |
|--------|---------------|
| **Version** | >=3.10.0, <4.0.0 |
| **Features Used** | Type hints, dataclasses, asyncio, `match` statements |
| **PEP Support** | PEP 604 (Union `\|`), PEP 612 (ParamSpec) |

```python
# Python 3.10+ features used throughout

# Union type syntax (PEP 604)
def process(data: str | None) -> dict | list:
    ...

# Match statements (PEP 634)
match message:
    case HumanMessage():
        return "human"
    case AIMessage():
        return "ai"

# ParamSpec for decorator typing (PEP 612)
from typing import ParamSpec, TypeVar
P = ParamSpec("P")
T = TypeVar("T")
```

### 2. Package Management - uv

**Tool:** [uv](https://github.com/astral-sh/uv) - Rust-based package manager

```bash
# Install dependencies
uv sync

# Run with specific group
uv run --group test pytest

# Add dependency
uv add langchain-openai

# Lock dependencies
uv lock
```

**Configuration:** `pyproject.toml`

```toml
[tool.uv]
managed = true
dev-dependencies = []

[tool.uv.sources]
# Local development with editable installs
langchain-core = { path = "../../core", editable = true }
```

**Lợi ích:**
- 10-100x faster than pip
- Deterministic builds với lockfiles
- Monorepo-friendly
- Rust performance

### 3. Data Validation - Pydantic v2

```python
# libs/core/langchain_core/tools/base.py

from pydantic import BaseModel, Field, ConfigDict

class BaseTool(RunnableSerializable):
    """Tool base class using Pydantic v2."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    name: str = Field(description="Tool name")
    description: str = Field(description="Tool description")
    args_schema: type[BaseModel] | None = Field(
        default=None,
        description="Schema for tool arguments"
    )
```

**Pydantic v2 Features Used:**

| Feature | Usage |
|---------|-------|
| `BaseModel` | Data classes for configs, messages, tools |
| `Field` | Field metadata, defaults, validation |
| `ConfigDict` | Model configuration |
| `model_validator` | Custom validation logic |
| `field_validator` | Field-level validation |
| `model_serializer` | Custom serialization |

```python
# Example: Message with validation
from pydantic import BaseModel, field_validator

class BaseMessage(BaseModel):
    content: str | list[ContentBlock]

    @field_validator("content", mode="before")
    @classmethod
    def coerce_content(cls, v):
        if isinstance(v, str):
            return v
        return list(v)
```

### 4. Async Support - asyncio

```python
# libs/core/langchain_core/runnables/base.py

import asyncio
from typing import AsyncIterator

class Runnable:
    def invoke(self, input: Input) -> Output:
        """Sync execution."""
        return asyncio.run(self.ainvoke(input))

    async def ainvoke(self, input: Input) -> Output:
        """Async execution - primary implementation."""
        ...

    async def astream(self, input: Input) -> AsyncIterator[Output]:
        """Async streaming."""
        ...

    async def abatch(
        self,
        inputs: list[Input],
        *,
        max_concurrency: int | None = None
    ) -> list[Output]:
        """Parallel async batch with concurrency control."""
        semaphore = asyncio.Semaphore(max_concurrency or len(inputs))

        async def coro(input):
            async with semaphore:
                return await self.ainvoke(input)

        return await asyncio.gather(*[coro(i) for i in inputs])
```

**Async Patterns:**
- `asyncio.gather()` cho parallel execution
- `asyncio.Semaphore` cho concurrency control
- `async for` cho streaming
- `asynccontextmanager` cho resource management

### 5. Retry Logic - Tenacity

```python
# libs/core/langchain_core/language_models/chat_models.py

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

class BaseChatModel:
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    )
    def _generate_with_retry(self, messages):
        return self._generate(messages)
```

**Tenacity Features:**
- Exponential backoff
- Conditional retry based on exception type
- Configurable stop conditions
- Callback hooks

### 6. Serialization

#### JSON + jsonpatch

```python
# libs/core/langchain_core/load/dump.py

import json
from langchain_core.load.serializable import Serializable

def dumpd(obj: Serializable) -> dict:
    """Serialize to dict."""
    return obj.to_dict()

def dumps(obj: Serializable) -> str:
    """Serialize to JSON string."""
    return json.dumps(dumpd(obj), default=str)
```

#### jsonpatch for Incremental Updates

```python
# libs/core/langchain_core/tracers/log_stream.py

import jsonpatch

class RunLog:
    """Log with JSON patch support for streaming updates."""

    def __add__(self, other: RunLogPatch) -> RunLog:
        """Apply patch to create new log state."""
        new_state = jsonpatch.apply_patch(
            self.state,
            other.ops
        )
        return RunLog(state=new_state)
```

#### PyYAML for Config

```python
# libs/core/langchain_core/prompts/loading.py

import yaml

def load_prompt_from_config(path: str) -> BasePromptTemplate:
    """Load prompt from YAML config."""
    with open(path) as f:
        config = yaml.safe_load(f)
    return _load_prompt_from_config(config)
```

### 7. Observability - LangSmith

```python
# Built-in tracing integration

from langsmith import Client

# Auto-tracing với environment variable
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=...

# Or manual
from langchain_core.tracers import LangChainTracer

tracer = LangChainTracer(project_name="my-project")
chain.invoke(input, config={"callbacks": [tracer]})
```

---

## Development Tools

### 1. Linting & Formatting - Ruff

```toml
# pyproject.toml

[tool.ruff]
target-version = "py310"
line-length = 88

[tool.ruff.lint]
select = [
    "E",   # pycodestyle errors
    "F",   # pyflakes
    "I",   # isort
    "B",   # flake8-bugbear
    "C4",  # flake8-comprehensions
    "UP",  # pyupgrade
]
ignore = [
    "E501",  # line too long (handled by formatter)
]

[tool.ruff.lint.isort]
known-first-party = ["langchain_core"]
```

**Commands:**

```bash
# Lint
make lint
# or
uv run ruff check .

# Format
make format
# or
uv run ruff format .
```

### 2. Type Checking - Mypy

```toml
# pyproject.toml

[tool.mypy]
python_version = "3.10"
strict = true
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true

[[tool.mypy.overrides]]
module = "tests.*"
disallow_untyped_defs = false
```

**Command:**

```bash
uv run --group lint mypy .
```

### 3. Testing - Pytest

```toml
# pyproject.toml

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
filterwarnings = [
    "ignore::DeprecationWarning",
]
markers = [
    "unit: Unit tests (no network)",
    "integration: Integration tests (network allowed)",
]
```

**Commands:**

```bash
# Unit tests only
make test
# or
uv run --group test pytest tests/unit_tests/

# Integration tests
uv run --group test pytest tests/integration_tests/

# Specific test
uv run --group test pytest tests/unit_tests/test_messages.py -v
```

**Testing Patterns:**

```python
# tests/unit_tests/test_messages.py

import pytest
from langchain_core.messages import HumanMessage, AIMessage

class TestMessages:
    def test_human_message_creation(self):
        msg = HumanMessage(content="Hello")
        assert msg.content == "Hello"
        assert msg.type == "human"

    @pytest.mark.asyncio
    async def test_async_invoke(self, mock_model):
        result = await mock_model.ainvoke([HumanMessage(content="Hi")])
        assert isinstance(result, AIMessage)

    @pytest.fixture
    def mock_model(self):
        from langchain_core.language_models.fake import FakeListChatModel
        return FakeListChatModel(responses=["Hello!"])
```

---

## Provider SDKs

| Provider | SDK | Version |
|----------|-----|---------|
| OpenAI | `openai` | >=1.109.1,<3.0.0 |
| Anthropic | `anthropic` | >=0.49.0,<1 |
| Google | `google-generativeai` | >=0.8.0,<1 |
| Mistral | `mistralai` | >=1.0.0 |
| Groq | `groq` | >=0.4.1 |
| Ollama | `ollama` | >=0.4.4 |
| HuggingFace | `transformers` | >=4.39.0 |
| Cohere | `cohere` | >=5.0.0 |

---

## Utility Libraries

| Library | Purpose | Used In |
|---------|---------|---------|
| `numpy` | Numerical operations | Embeddings, similarity |
| `httpx` | Async HTTP client | Some providers (Ollama) |
| `requests` | Sync HTTP client | Legacy integrations |
| `SQLAlchemy` | Database ORM | Memory, vector stores |
| `tiktoken` | Token counting | OpenAI models |
| `pillow` | Image processing | Multimodal support |

---

## CI/CD Stack

```mermaid
graph LR
    subgraph "GitHub Actions"
        LINT[Lint Check<br/>ruff + mypy]
        TEST[Unit Tests<br/>pytest]
        INT[Integration Tests<br/>pytest + providers]
        BUILD[Build<br/>uv build]
        PUBLISH[Publish<br/>PyPI]
    end

    PR[Pull Request] --> LINT
    LINT --> TEST
    TEST --> INT
    INT --> BUILD
    BUILD --> PUBLISH
```

**Workflow files:** `.github/workflows/`

---

## File References

| Component | File |
|-----------|------|
| Core pyproject | `libs/core/pyproject.toml` |
| Ruff config | `libs/core/pyproject.toml` [tool.ruff] |
| Mypy config | `libs/core/pyproject.toml` [tool.mypy] |
| Pytest config | `libs/core/pyproject.toml` [tool.pytest] |
| Makefile | `libs/core/Makefile` |
| GitHub workflows | `.github/workflows/` |

---

## Key Takeaways

1. **Modern Python Stack**: Python 3.10+ với full type hints, dataclasses, và match statements

2. **Fast Package Management**: `uv` (Rust-based) thay thế pip/poetry cho 10-100x faster installs

3. **Pydantic v2 Foundation**: Data validation và serialization built on Pydantic v2

4. **Async-First Design**: Native asyncio support cho high-performance applications

5. **Minimal Dependencies**: Core chỉ có ~7 dependencies để giữ installation nhẹ và avoid conflicts

6. **Robust Retry**: `tenacity` cho automatic retry với exponential backoff

7. **Built-in Observability**: LangSmith integration cho tracing và monitoring

8. **Consistent Tooling**: Ruff (lint+format) + Mypy (types) + Pytest (tests) across all packages
