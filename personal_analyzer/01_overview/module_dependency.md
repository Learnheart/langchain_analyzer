# Module Dependency Graph

## TL;DR

LangChain có dependency graph dạng layered: `langchain-core` là foundation không depend on providers, partner packages depend on core + provider SDKs, và `langchain-classic` depend on core + nhiều optional dependencies. Cấu trúc này cho phép minimal installations và clear separation of concerns.

---

## Dependency Graph Tổng Quan

```mermaid
graph TB
    subgraph "Tier 1 - Core"
        CORE[langchain-core<br/>v1.2.7]
    end

    subgraph "Tier 2 - Implementations"
        LC[langchain v1<br/>v1.2.7]
        LCC[langchain-classic<br/>v1.0.1]

        subgraph "Partners"
            OAI[langchain-openai]
            ANT[langchain-anthropic]
            GGL[langchain-google-genai]
            MIS[langchain-mistralai]
            GRQ[langchain-groq]
            OLM[langchain-ollama]
            HF[langchain-huggingface]
            FW[langchain-fireworks]
            DS[langchain-deepseek]
            XAI[langchain-xai]
            PPL[langchain-perplexity]
            CHR[langchain-chroma]
            QDR[langchain-qdrant]
            EXA[langchain-exa]
            NOM[langchain-nomic]
        end
    end

    subgraph "Tier 3 - Utilities"
        TS[text-splitters]
        ST[standard-tests]
        MP[model-profiles]
    end

    subgraph "External"
        LG[langgraph]
        LS[langsmith]
    end

    %% Core dependencies
    CORE --> LS

    %% Tier 2 to Core
    LC --> CORE
    LC --> LG
    LCC --> CORE
    LCC --> TS

    OAI --> CORE
    ANT --> CORE
    GGL --> CORE
    MIS --> CORE
    GRQ --> CORE
    OLM --> CORE
    HF --> CORE
    FW --> CORE
    DS --> CORE
    XAI --> CORE
    PPL --> CORE
    CHR --> CORE
    QDR --> CORE
    EXA --> CORE
    NOM --> CORE

    %% Utilities to Core
    TS --> CORE
    ST --> CORE
    MP --> CORE

    style CORE fill:#e3f2fd
    style LC fill:#e8f5e9
    style LCC fill:#fff8e1
```

---

## langchain-core Dependencies

```mermaid
graph LR
    subgraph "langchain-core"
        CORE[langchain-core<br/>v1.2.7]
    end

    subgraph "Required Dependencies"
        PYD[pydantic<br/>>=2.7.4,<3.0.0]
        TEN[tenacity<br/>>=8.1.0,<10]
        YAML[PyYAML<br/>>=5.3]
        JP[jsonpatch<br/>>=1.33,<2.0]
        PKU[packaging<br/>>=23.2,<25]
        TP[typing_extensions<br/>>=4.7]
        LS[langsmith<br/>>=0.3.42,<0.5]
    end

    CORE --> PYD
    CORE --> TEN
    CORE --> YAML
    CORE --> JP
    CORE --> PKU
    CORE --> TP
    CORE --> LS

    style CORE fill:#e3f2fd
```

**pyproject.toml reference:** `libs/core/pyproject.toml`

```toml
[project]
name = "langchain-core"
version = "1.2.7"
dependencies = [
    "langsmith>=0.3.42,<0.5",
    "tenacity>=8.1.0,!=8.4.0,<10",
    "pydantic>=2.7.4,<3.0.0",
    "PyYAML>=5.3",
    "jsonpatch>=1.33,<2.0",
    "packaging>=23.2,<25",
    "typing_extensions>=4.7",
]
requires-python = ">=3.10.0,<4.0.0"
```

**Đặc điểm:**
- Không depend on bất kỳ LLM provider SDK nào
- Minimal dependencies cho fast startup
- `langsmith` cho tracing integration
- `pydantic` cho data validation
- `tenacity` cho retry logic

---

## Partner Package Dependencies

### langchain-openai

```mermaid
graph LR
    subgraph "langchain-openai"
        OAI[langchain-openai]
    end

    subgraph "Dependencies"
        CORE[langchain-core<br/>>=1.2.6,<2.0.0]
        OAISDK[openai<br/>>=1.109.1,<3.0.0]
        TIK[tiktoken<br/>>=0.7.0,<1.0.0]
    end

    OAI --> CORE
    OAI --> OAISDK
    OAI --> TIK

    style OAI fill:#c8e6c9
```

```toml
# libs/partners/openai/pyproject.toml
[project]
dependencies = [
    "langchain-core>=1.2.6,<2.0.0",
    "openai>=1.109.1,<3.0.0",
    "tiktoken>=0.7.0,<1.0.0",
]
```

### langchain-anthropic

```mermaid
graph LR
    subgraph "langchain-anthropic"
        ANT[langchain-anthropic]
    end

    subgraph "Dependencies"
        CORE[langchain-core<br/>>=1.2.6,<2.0.0]
        ANTSDK[anthropic<br/>>=0.49.0,<1]
    end

    ANT --> CORE
    ANT --> ANTSDK

    style ANT fill:#ffe0b2
```

```toml
# libs/partners/anthropic/pyproject.toml
[project]
dependencies = [
    "langchain-core>=1.2.6,<2.0.0",
    "anthropic>=0.49.0,<1",
]
```

### langchain-google-genai

```mermaid
graph LR
    subgraph "langchain-google-genai"
        GGL[langchain-google-genai]
    end

    subgraph "Dependencies"
        CORE[langchain-core<br/>>=1.2.6,<2.0.0]
        GGLSDK[google-generativeai<br/>>=0.8.0,<1]
        PIL[pillow<br/>>=10.0.0,<11]
    end

    GGL --> CORE
    GGL --> GGLSDK
    GGL --> PIL

    style GGL fill:#bbdefb
```

### Các Partner khác

| Package | Core Version | Provider SDK | Additional |
|---------|--------------|--------------|------------|
| langchain-mistralai | >=1.2.6 | mistralai>=1.0.0 | - |
| langchain-groq | >=1.2.6 | groq>=0.4.1 | - |
| langchain-ollama | >=1.2.6 | ollama>=0.4.4 | httpx |
| langchain-huggingface | >=1.2.6 | transformers>=4.39.0 | sentence-transformers |
| langchain-fireworks | >=1.2.6 | fireworks-ai>=0.9.0 | - |
| langchain-chroma | >=1.2.6 | chromadb>=0.4.0 | - |
| langchain-qdrant | >=1.2.6 | qdrant-client>=1.9 | - |

---

## langchain (v1) Dependencies

```mermaid
graph LR
    subgraph "langchain v1"
        LC[langchain<br/>v1.2.7]
    end

    subgraph "Dependencies"
        CORE[langchain-core<br/>>=1.2.7,<1.3.0]
        LG[langgraph<br/>>=0.3.25,<1.0.0]
        PYD[pydantic<br/>>=2.7.4,<3.0.0]
    end

    LC --> CORE
    LC --> LG
    LC --> PYD

    style LC fill:#e8f5e9
```

```toml
# libs/langchain_v1/pyproject.toml
[project]
name = "langchain"
version = "1.2.7"
dependencies = [
    "langchain-core>=1.2.7,<1.3.0",
    "langgraph>=0.3.25,<1.0.0",
    "pydantic>=2.7.4,<3.0.0",
]
```

**Đặc điểm:**
- Tight version coupling với `langchain-core` (patch version)
- Depends on `langgraph` cho modern agent patterns
- Very minimal - acts as thin wrapper

---

## langchain-classic Dependencies

```mermaid
graph LR
    subgraph "langchain-classic"
        LCC[langchain-classic<br/>v1.0.1]
    end

    subgraph "Required"
        CORE[langchain-core<br/>>=1.2.6,<2.0.0]
        TS[langchain-text-splitters<br/>>=0.3.8,<1.0.0]
        SQLAlchemy[SQLAlchemy<br/>>=1.4,<3]
        REQ[requests<br/>>=2,<3]
        YAML[PyYAML<br/>>=5.3]
        NP[numpy<br/>>=1.26.4,<3]
    end

    subgraph "Optional Groups"
        OPT1[llms: openai, anthropic, ...]
        OPT2[embeddings: cohere, ...]
        OPT3[tools: wikipedia, arxiv, ...]
    end

    LCC --> CORE
    LCC --> TS
    LCC --> SQLAlchemy
    LCC --> REQ
    LCC --> YAML
    LCC --> NP

    LCC -.-> OPT1
    LCC -.-> OPT2
    LCC -.-> OPT3

    style LCC fill:#fff8e1
```

```toml
# libs/langchain/pyproject.toml (langchain-classic)
[project]
name = "langchain-classic"
version = "1.0.1"
dependencies = [
    "langchain-core>=1.2.6,<2.0.0",
    "langchain-text-splitters>=0.3.8,<1.0.0",
    "SQLAlchemy>=1.4,<3",
    "requests>=2,<3",
    "PyYAML>=5.3",
    "numpy>=1.26.4,<3",
]

[project.optional-dependencies]
llms = ["openai>=1.0.0", "anthropic>=0.3.0", ...]
embeddings = ["cohere>=4.0.0", ...]
tools = ["wikipedia>=1.4.0", "arxiv>=1.4", ...]
```

---

## Internal Module Dependencies trong langchain-core

```mermaid
graph TB
    subgraph "langchain_core"
        subgraph "Foundation"
            SERIAL[load/serializable.py<br/>Serializable]
            EXCEPT[exceptions.py]
            GLOBAL[globals.py]
        end

        subgraph "Core Abstractions"
            RUN[runnables/base.py<br/>Runnable]
            MSG[messages/base.py<br/>BaseMessage]
            PROMPT[prompts/base.py<br/>BasePromptTemplate]
            PARSER[output_parsers/base.py<br/>BaseOutputParser]
        end

        subgraph "Component Abstractions"
            LM[language_models/base.py<br/>BaseLanguageModel]
            CHAT[language_models/chat_models.py<br/>BaseChatModel]
            LLM[language_models/llms.py<br/>BaseLLM]
            TOOL[tools/base.py<br/>BaseTool]
            RET[retrievers.py<br/>BaseRetriever]
            VS[vectorstores/base.py<br/>VectorStore]
            EMB[embeddings/embeddings.py<br/>Embeddings]
        end

        subgraph "Infrastructure"
            CB[callbacks/base.py<br/>BaseCallbackHandler]
            TRACE[tracers/base.py<br/>Tracer]
            CACHE[caches.py<br/>BaseCache]
        end
    end

    %% Foundation dependencies
    RUN --> SERIAL
    MSG --> SERIAL

    %% Core to Runnable
    PROMPT --> RUN
    PARSER --> RUN
    LM --> RUN
    TOOL --> RUN
    RET --> RUN

    %% Component dependencies
    CHAT --> LM
    CHAT --> MSG
    LLM --> LM
    CHAT --> TOOL
    RET --> MSG

    %% Infrastructure
    RUN --> CB
    CB --> TRACE
```

---

## Import Dependencies Analysis

### Lazy Loading Pattern

```python
# libs/core/langchain_core/language_models/__init__.py

from typing import TYPE_CHECKING

# Static type hints (không import runtime)
if TYPE_CHECKING:
    from langchain_core.language_models.base import BaseLanguageModel
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.language_models.llms import BaseLLM

# Dynamic import map
_dynamic_imports = {
    "BaseLanguageModel": "base",
    "BaseChatModel": "chat_models",
    "BaseLLM": "llms",
}

def __getattr__(attr_name: str) -> object:
    """Lazy load on first access."""
    module_name = _dynamic_imports.get(attr_name)
    if module_name is None:
        raise AttributeError(f"module has no attribute '{attr_name}'")

    from langchain_core._import_utils import import_attr
    result = import_attr(attr_name, module_name, __spec__.parent)
    globals()[attr_name] = result  # Cache for next access
    return result
```

**Lợi ích:**
- Giảm startup time đáng kể
- Avoid circular imports
- Type checking vẫn hoạt động
- Memory efficient

### Circular Import Prevention

```python
# Pattern để avoid circular imports

# BAD - direct import at module level
from langchain_core.messages import AIMessage  # Might cause circular

# GOOD - conditional import
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.messages import AIMessage

# Runtime import when needed
def some_function():
    from langchain_core.messages import AIMessage
    return AIMessage(content="...")
```

---

## Version Compatibility Matrix

| Package | Python | langchain-core | Notes |
|---------|--------|----------------|-------|
| langchain-core | >=3.10,<4.0 | - | Foundation |
| langchain | >=3.10,<4.0 | >=1.2.7,<1.3.0 | Tight coupling |
| langchain-classic | >=3.10,<4.0 | >=1.2.6,<2.0.0 | Looser coupling |
| langchain-openai | >=3.9,<4.0 | >=1.2.6,<2.0.0 | Standard |
| langchain-anthropic | >=3.9,<4.0 | >=1.2.6,<2.0.0 | Standard |

---

## Installation Patterns

### Minimal Installation (Core Only)

```bash
pip install langchain-core
# Dependencies: pydantic, tenacity, langsmith, PyYAML, jsonpatch
```

### Single Provider

```bash
pip install langchain-openai
# Gets: langchain-core + openai + tiktoken

pip install langchain-anthropic
# Gets: langchain-core + anthropic
```

### Full Stack (Legacy)

```bash
pip install langchain-classic[all]
# Gets: langchain-core + text-splitters + SQLAlchemy + numpy + nhiều optional
```

### Modern Stack

```bash
pip install langchain langgraph
# Gets: langchain-core + langgraph + pydantic
```

---

## Dependency Conflict Prevention

### Partner Isolation

Mỗi partner package isolated:

```
langchain-openai
├── langchain-core (shared)
└── openai SDK (isolated)

langchain-anthropic
├── langchain-core (shared)
└── anthropic SDK (isolated)
```

**Không có cross-partner dependencies** → Không có conflicts giữa providers

### Local Development với uv.sources

```toml
# libs/partners/openai/pyproject.toml
[tool.uv.sources]
langchain-core = { path = "../../core", editable = true }
```

Cho phép develop với local editable installs mà vẫn maintain clean dependencies cho production.

---

## File References

| Component | File |
|-----------|------|
| Core dependencies | `libs/core/pyproject.toml` |
| langchain v1 deps | `libs/langchain_v1/pyproject.toml` |
| langchain-classic deps | `libs/langchain/pyproject.toml` |
| OpenAI partner deps | `libs/partners/openai/pyproject.toml` |
| Anthropic partner deps | `libs/partners/anthropic/pyproject.toml` |
| Import utilities | `libs/core/langchain_core/_import_utils.py` |
| Dynamic imports example | `libs/core/langchain_core/language_models/__init__.py` |

---

## Key Takeaways

1. **Layered Dependencies**: Core → Partners → Apps. Mỗi layer chỉ depend on layer dưới

2. **Minimal Core**: `langchain-core` không depend on LLM SDKs, giữ installation nhẹ

3. **Partner Isolation**: Mỗi provider có package riêng, không có cross-dependencies

4. **Lazy Loading**: Dynamic imports giảm startup time và tránh circular dependencies

5. **Version Strategy**: Partners dùng loose coupling (`>=1.2.6,<2.0.0`), langchain v1 dùng tight coupling (`>=1.2.7,<1.3.0`)

6. **Optional Dependencies**: langchain-classic dùng optional groups cho tools/providers để minimize default install

7. **Local Development**: `uv.sources` cho phép editable installs trong development
