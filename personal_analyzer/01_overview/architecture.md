# Kiến Trúc Tổng Quan LangChain

## TL;DR

LangChain là một monorepo Python với kiến trúc 3 lớp: **Core** (abstractions), **Implementation** (langchain + partners), và **Legacy** (langchain-classic). Tất cả components đều implement `Runnable` interface cho phép composable và async-first execution. Kiến trúc này tách biệt rõ ràng interface và implementation, cho phép dễ dàng extend và maintain.

---

## Sơ Đồ Kiến Trúc Tổng Quan

```mermaid
graph TB
    subgraph "Application Layer"
        APP[User Application]
    end

    subgraph "Implementation Layer"
        subgraph "Modern Stack"
            LC[langchain v1<br/>Thin Wrapper]
            LG[langgraph<br/>Agent Orchestration]
        end

        subgraph "Legacy Stack"
            LCC[langchain-classic<br/>Full Features]
        end

        subgraph "Partner Integrations"
            OAI[langchain-openai]
            ANT[langchain-anthropic]
            GGL[langchain-google-genai]
            OLM[langchain-ollama]
            MORE[... 11+ more]
        end
    end

    subgraph "Core Layer"
        CORE[langchain-core<br/>Base Abstractions]
    end

    subgraph "Utility Layer"
        TS[text-splitters]
        ST[standard-tests]
        MP[model-profiles]
    end

    APP --> LC
    APP --> LCC
    APP --> OAI
    APP --> ANT

    LC --> CORE
    LC --> LG
    LCC --> CORE
    LCC --> TS

    OAI --> CORE
    ANT --> CORE
    GGL --> CORE
    OLM --> CORE
    MORE --> CORE

    ST --> CORE
    MP --> CORE

    style CORE fill:#e1f5fe
    style LC fill:#c8e6c9
    style LCC fill:#fff3e0
```

---

## Cấu Trúc Monorepo

```
langchain/
├── libs/
│   ├── core/                 # langchain-core - Base abstractions
│   │   └── langchain_core/
│   │       ├── language_models/   # LLM abstractions
│   │       ├── runnables/         # LCEL execution protocol
│   │       ├── messages/          # Chat message types
│   │       ├── prompts/           # Prompt templates
│   │       ├── output_parsers/    # Output parsing
│   │       ├── tools/             # Tool definitions
│   │       ├── callbacks/         # Event system
│   │       └── ...
│   │
│   ├── langchain_v1/         # langchain - Modern thin wrapper
│   │   └── langchain/
│   │       ├── agents/            # Modern agent patterns
│   │       └── ...                # Re-exports from core
│   │
│   ├── langchain/            # langchain-classic - Legacy full features
│   │   └── langchain_classic/
│   │       ├── agents/            # 10+ agent patterns
│   │       ├── chains/            # 45+ chain patterns
│   │       ├── memory/            # Memory implementations
│   │       ├── tools/             # 50+ tool integrations
│   │       └── ...
│   │
│   ├── partners/             # Third-party integrations
│   │   ├── openai/
│   │   ├── anthropic/
│   │   ├── google-genai/
│   │   ├── ollama/
│   │   └── ... (15+ packages)
│   │
│   ├── text-splitters/       # Document chunking
│   ├── standard-tests/       # Shared test suite
│   └── model-profiles/       # Model configurations
│
├── .github/                  # CI/CD workflows
└── README.md
```

---

## Kiến Trúc 3 Lớp Chi Tiết

### Layer 1: Core Abstractions (`langchain-core`)

**Mục đích**: Định nghĩa interfaces và protocols, không có implementation cụ thể.

```mermaid
classDiagram
    class Runnable {
        <<interface>>
        +invoke(input) Output
        +ainvoke(input) Output
        +batch(inputs) List~Output~
        +stream(input) Iterator~Output~
        +pipe(other) RunnableSequence
    }

    class RunnableSerializable {
        +input_schema
        +output_schema
        +to_dict()
        +from_dict()
    }

    class BaseLanguageModel {
        +invoke(input)
        +generate_prompt()
    }

    class BaseChatModel {
        +_generate(messages)
        +bind_tools(tools)
    }

    class BaseLLM {
        +_generate(prompts)
    }

    class BasePromptTemplate {
        +format_prompt()
        +partial()
    }

    class BaseOutputParser {
        +parse(text)
        +parse_with_prompt()
    }

    class BaseTool {
        +name: str
        +description: str
        +_run()
        +_arun()
    }

    class BaseRetriever {
        +get_relevant_documents()
    }

    Runnable <|-- RunnableSerializable
    RunnableSerializable <|-- BaseLanguageModel
    RunnableSerializable <|-- BasePromptTemplate
    RunnableSerializable <|-- BaseOutputParser
    RunnableSerializable <|-- BaseTool
    RunnableSerializable <|-- BaseRetriever
    BaseLanguageModel <|-- BaseChatModel
    BaseLanguageModel <|-- BaseLLM
```

**Key Components:**

| Component | File | Mục Đích |
|-----------|------|----------|
| `Runnable` | `runnables/base.py` | Universal execution interface |
| `BaseChatModel` | `language_models/chat_models.py` | Chat model interface (message in/out) |
| `BaseLLM` | `language_models/llms.py` | LLM interface (string in/out) |
| `BaseMessage` | `messages/base.py` | Chat message protocol |
| `BasePromptTemplate` | `prompts/base.py` | Prompt composition |
| `BaseOutputParser` | `output_parsers/base.py` | Structured output parsing |
| `BaseTool` | `tools/base.py` | Tool definition for agents |
| `BaseRetriever` | `retrievers.py` | Document retrieval interface |

### Layer 2: Implementation

#### 2a. Modern Stack (`langchain` v1)

Thin wrapper linking to core + langgraph:

```python
# libs/langchain_v1/langchain/__init__.py
# Minimal - chỉ version và re-exports
from langchain.version import VERSION
```

**Đặc điểm:**
- Intentionally minimal
- Delegates to `langchain-core` for abstractions
- Uses `langgraph` for agent orchestration
- No new features added to chains/agents here

#### 2b. Legacy Stack (`langchain-classic`)

Full-featured implementation cho backward compatibility:

- **10+ Agent Patterns**: ReAct, MRKL, OpenAI Functions, JSON Chat, etc.
- **45+ Chain Patterns**: LLMChain, RAG, QA, Summarization, SQL, etc.
- **Memory Systems**: Buffer, Summary, Entity, Token Buffer
- **50+ Tools**: Wikipedia, Arxiv, Search, Python REPL, SQL, etc.

#### 2c. Partner Integrations

Mỗi provider có package riêng biệt:

```mermaid
graph LR
    subgraph "Partner Pattern"
        PKG[langchain-{provider}]
        PKG --> CM[ChatModel]
        PKG --> LM[LLM]
        PKG --> EMB[Embeddings]
        PKG --> TC[Tool Conversion]
    end

    CM --> CORE[langchain-core]
    LM --> CORE
    EMB --> CORE

    SDK[Provider SDK] --> PKG
```

---

## Runnable Interface - Core Protocol

Tất cả components đều implement `Runnable`:

```python
# libs/core/langchain_core/runnables/base.py

class Runnable(Generic[Input, Output], ABC):
    """Universal interface for composable components."""

    @abstractmethod
    def invoke(self, input: Input, config: RunnableConfig = None) -> Output:
        """Synchronous execution."""

    async def ainvoke(self, input: Input, config: RunnableConfig = None) -> Output:
        """Async execution."""

    def batch(self, inputs: List[Input], config: RunnableConfig = None) -> List[Output]:
        """Parallel batch execution."""

    def stream(self, input: Input, config: RunnableConfig = None) -> Iterator[Output]:
        """Streaming output."""

    def pipe(self, other: Runnable) -> RunnableSequence:
        """Compose with another Runnable using | operator."""
```

**Lợi ích của Runnable pattern:**

1. **Composability**: Combine components với `|` operator
2. **Consistency**: Tất cả components có cùng API
3. **Async-first**: Mọi operation đều có async variant
4. **Streaming**: Built-in streaming support
5. **Batching**: Automatic parallel execution

---

## Data Flow Architecture

```mermaid
sequenceDiagram
    participant User
    participant Prompt as PromptTemplate
    participant Model as ChatModel
    participant Parser as OutputParser
    participant Tool as BaseTool
    participant Callback as CallbackHandler

    User->>Prompt: Input variables
    Prompt->>Prompt: format_prompt()
    Prompt->>Model: List[BaseMessage]

    Note over Model: Model processing
    Model-->>Callback: on_llm_start
    Model->>Model: _generate()
    Model-->>Callback: on_llm_end

    alt Has tool_calls
        Model->>Tool: ToolCall
        Tool->>Tool: _run()
        Tool->>Model: ToolMessage
    end

    Model->>Parser: AIMessage
    Parser->>Parser: parse()
    Parser->>User: Structured Output
```

---

## Serialization Architecture

```mermaid
graph LR
    subgraph "Serialization Flow"
        OBJ[Object] --> DUMP[dumpd/dumps]
        DUMP --> DICT[Dict/JSON]
        DICT --> LOAD[load/loads]
        LOAD --> OBJ2[Recreated Object]
    end

    subgraph "Registry"
        MAP[load/mapping.py]
        MAP --> CLS[Class Registry]
    end

    LOAD --> MAP
```

Mỗi `RunnableSerializable` có thể serialize/deserialize:

```python
# Serialize
from langchain_core.load import dumpd, dumps
data = dumpd(chain)  # To dict
json_str = dumps(chain)  # To JSON

# Deserialize
from langchain_core.load import load, loads
chain = load(data)  # From dict
chain = loads(json_str)  # From JSON
```

---

## Callback/Tracing System

```mermaid
graph TB
    subgraph "Callback Flow"
        RUN[Runnable.invoke] --> MGR[CallbackManager]
        MGR --> H1[StdOutHandler]
        MGR --> H2[FileHandler]
        MGR --> H3[LangSmithTracer]
        MGR --> H4[Custom Handler]
    end

    subgraph "Events"
        E1[on_llm_start]
        E2[on_llm_end]
        E3[on_chain_start]
        E4[on_tool_start]
        E5[on_retriever_start]
    end

    MGR --> E1
    MGR --> E2
    MGR --> E3
    MGR --> E4
    MGR --> E5
```

---

## File References

| Component | Location |
|-----------|----------|
| Runnable base | `libs/core/langchain_core/runnables/base.py` |
| Chat models | `libs/core/langchain_core/language_models/chat_models.py` |
| Messages | `libs/core/langchain_core/messages/` |
| Prompts | `libs/core/langchain_core/prompts/` |
| Tools | `libs/core/langchain_core/tools/` |
| Callbacks | `libs/core/langchain_core/callbacks/` |
| Serialization | `libs/core/langchain_core/load/` |
| Legacy agents | `libs/langchain/langchain_classic/agents/` |
| Legacy chains | `libs/langchain/langchain_classic/chains/` |
| OpenAI partner | `libs/partners/openai/langchain_openai/` |
| Anthropic partner | `libs/partners/anthropic/langchain_anthropic/` |

---

## Key Takeaways

1. **3-Layer Architecture**: Core (abstractions) → Implementation (modern/legacy) → Partners (integrations) cho phép separation of concerns rõ ràng

2. **Runnable Protocol**: Tất cả components implement `Runnable` interface, enabling composability và consistent API across the entire framework

3. **Dual Stack Strategy**: Modern stack (`langchain` v1) cho new development, legacy stack (`langchain-classic`) cho backward compatibility

4. **Partner Isolation**: Mỗi LLM provider có package riêng, chỉ depend on `langchain-core`, giúp minimize dependencies

5. **Lazy Loading**: Sử dụng dynamic imports qua `__getattr__()` để giảm startup time và avoid circular dependencies

6. **Async-First Design**: Mọi operation đều có async variant, cho phép high-performance applications

7. **Observable by Default**: Callback system cho phép tracing và monitoring mà không cần modify code
