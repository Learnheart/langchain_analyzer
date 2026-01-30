# Entry Points và Luồng Chính

## TL;DR

LangChain có multiple entry points tùy theo use case: `langchain-core` cho base abstractions, `langchain` cho modern apps, `langchain-classic` cho legacy features, và partner packages cho specific LLM providers. Main execution flow đi qua `Runnable.invoke()` → callbacks → model → output parsing.

---

## Entry Points theo Package

### 1. langchain-core - Base Abstractions

```python
# Primary entry points cho developers building on LangChain
from langchain_core.language_models import BaseChatModel, BaseLLM
from langchain_core.runnables import Runnable, RunnableSequence, chain
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.tools import BaseTool, tool
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.callbacks import BaseCallbackHandler
```

**File reference:** `libs/core/langchain_core/__init__.py`

### 2. langchain (v1) - Modern Thin Wrapper

```python
# Re-exports from langchain-core + modern agent patterns
from langchain.agents import create_agent

# Most imports redirect to langchain-core
from langchain.chat_models import BaseChatModel  # → langchain_core
from langchain.llms import BaseLLM               # → langchain_core
```

**File reference:** `libs/langchain_v1/langchain/__init__.py`

### 3. langchain-classic - Full Legacy Features

```python
# Legacy agents
from langchain_classic.agents import (
    AgentExecutor,
    initialize_agent,
    create_openai_tools_agent,
    create_react_agent,
    ZeroShotAgent,
)

# Legacy chains
from langchain_classic.chains import (
    LLMChain,
    ConversationChain,
    RetrievalQA,
    ConversationalRetrievalChain,
)

# Memory systems
from langchain_classic.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
    ConversationBufferWindowMemory,
)

# Tools (50+)
from langchain_classic.tools import (
    WikipediaQueryRun,
    ArxivAPIWrapper,
    PythonREPLTool,
    ShellTool,
)
```

**File reference:** `libs/langchain/langchain_classic/__init__.py`

### 4. Partner Packages - LLM Providers

```python
# OpenAI
from langchain_openai import ChatOpenAI, OpenAI, OpenAIEmbeddings

# Anthropic
from langchain_anthropic import ChatAnthropic, AnthropicLLM

# Google
from langchain_google_genai import ChatGoogleGenerativeAI

# Ollama (local)
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Mistral
from langchain_mistralai import ChatMistralAI

# Groq
from langchain_groq import ChatGroq
```

---

## Main Execution Flows

### Flow 1: Simple Chat Completion

```mermaid
sequenceDiagram
    participant App
    participant ChatModel
    participant Provider as LLM Provider
    participant Callback

    App->>ChatModel: model.invoke(messages)
    ChatModel->>Callback: on_chat_model_start()
    ChatModel->>Provider: API call
    Provider-->>ChatModel: Response
    ChatModel->>Callback: on_chat_model_end()
    ChatModel-->>App: AIMessage
```

**Code Example:**

```python
# libs/partners/openai/langchain_openai/chat_models/base.py

from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4")

# Entry point: invoke()
response = model.invoke([
    HumanMessage(content="Hello!")
])
# Returns: AIMessage(content="Hi there!")
```

### Flow 2: Prompt → Model → Parser Chain (LCEL)

```mermaid
sequenceDiagram
    participant App
    participant Prompt as ChatPromptTemplate
    participant Model as ChatModel
    participant Parser as OutputParser

    App->>Prompt: chain.invoke({"topic": "AI"})
    Prompt->>Prompt: format_prompt()
    Prompt->>Model: List[BaseMessage]
    Model->>Model: _generate()
    Model->>Parser: AIMessage
    Parser->>Parser: parse()
    Parser-->>App: Parsed Output
```

**Code Example:**

```python
# LCEL chain composition
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}")
])

model = ChatOpenAI(model="gpt-4")
parser = StrOutputParser()

# Compose với | operator
chain = prompt | model | parser

# Entry point: chain.invoke()
result = chain.invoke({"question": "What is AI?"})
```

### Flow 3: Agent với Tools (Legacy)

```mermaid
sequenceDiagram
    participant App
    participant Executor as AgentExecutor
    participant Agent
    participant Model as ChatModel
    participant Tool

    App->>Executor: executor.invoke({"input": "..."})

    loop Agent Loop
        Executor->>Agent: Plan next action
        Agent->>Model: Generate action
        Model-->>Agent: Action or Final Answer

        alt Has Tool Call
            Agent->>Executor: AgentAction
            Executor->>Tool: tool.invoke()
            Tool-->>Executor: Observation
            Executor->>Agent: Add observation
        else Final Answer
            Agent->>Executor: AgentFinish
        end
    end

    Executor-->>App: Final result
```

**Code Example:**

```python
# libs/langchain/langchain_classic/agents/agent.py

from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
from langchain_classic.tools import WikipediaQueryRun
from langchain_openai import ChatOpenAI

# Setup
model = ChatOpenAI(model="gpt-4")
tools = [WikipediaQueryRun()]
agent = create_openai_tools_agent(model, tools, prompt)

# Executor wraps agent
executor = AgentExecutor(agent=agent, tools=tools)

# Entry point
result = executor.invoke({"input": "Tell me about LangChain"})
```

### Flow 4: RAG (Retrieval Augmented Generation)

```mermaid
sequenceDiagram
    participant App
    participant Chain as RAG Chain
    participant Retriever
    participant VectorStore
    participant Model as ChatModel

    App->>Chain: chain.invoke({"question": "..."})
    Chain->>Retriever: get_relevant_documents()
    Retriever->>VectorStore: similarity_search()
    VectorStore-->>Retriever: Documents
    Retriever-->>Chain: List[Document]
    Chain->>Chain: Format prompt with docs
    Chain->>Model: invoke()
    Model-->>Chain: AIMessage
    Chain-->>App: Answer
```

**Code Example:**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

# Setup retriever
embeddings = OpenAIEmbeddings()
vectorstore = InMemoryVectorStore(embeddings)
retriever = vectorstore.as_retriever()

# RAG prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer based on context: {context}"),
    ("human", "{question}")
])

# LCEL RAG chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI()
    | StrOutputParser()
)

# Entry point
answer = chain.invoke("What is LangChain?")
```

---

## Runnable Execution Entry Points

### invoke() - Synchronous Single Input

```python
# libs/core/langchain_core/runnables/base.py:596

def invoke(
    self,
    input: Input,
    config: Optional[RunnableConfig] = None,
    **kwargs: Any
) -> Output:
    """Transform single input to output."""
```

### ainvoke() - Async Single Input

```python
# libs/core/langchain_core/runnables/base.py:664

async def ainvoke(
    self,
    input: Input,
    config: Optional[RunnableConfig] = None,
    **kwargs: Any
) -> Output:
    """Async transform single input to output."""
```

### batch() - Parallel Multiple Inputs

```python
# libs/core/langchain_core/runnables/base.py:734

def batch(
    self,
    inputs: List[Input],
    config: Optional[Union[RunnableConfig, List[RunnableConfig]]] = None,
    *,
    return_exceptions: bool = False,
    **kwargs: Any
) -> List[Output]:
    """Transform multiple inputs in parallel."""
```

### stream() - Streaming Output

```python
# libs/core/langchain_core/runnables/base.py:908

def stream(
    self,
    input: Input,
    config: Optional[RunnableConfig] = None,
    **kwargs: Any
) -> Iterator[Output]:
    """Stream output chunks."""
```

### astream_events() - Async Event Stream

```python
# libs/core/langchain_core/runnables/base.py:1240

async def astream_events(
    self,
    input: Input,
    config: Optional[RunnableConfig] = None,
    *,
    version: Literal["v1", "v2"],
    **kwargs: Any
) -> AsyncIterator[StreamEvent]:
    """Stream events from all components in chain."""
```

---

## RunnableConfig - Execution Configuration

```python
# libs/core/langchain_core/runnables/config.py

@dataclass
class RunnableConfig:
    """Configuration for Runnable execution."""

    tags: List[str] = field(default_factory=list)
    """Tags for tracing."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Metadata for tracing."""

    callbacks: Optional[Callbacks] = None
    """Callback handlers."""

    run_name: Optional[str] = None
    """Name for this run."""

    max_concurrency: Optional[int] = None
    """Max parallel executions for batch."""

    recursion_limit: int = 25
    """Max recursion depth."""

    configurable: Dict[str, Any] = field(default_factory=dict)
    """Configurable parameters."""
```

**Usage:**

```python
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks import StdOutCallbackHandler

config = RunnableConfig(
    tags=["production", "user-123"],
    metadata={"session_id": "abc"},
    callbacks=[StdOutCallbackHandler()],
    max_concurrency=5,
)

result = chain.invoke(input, config=config)
```

---

## Initialization Entry Points

### Chat Model Initialization

```python
# libs/partners/openai/langchain_openai/chat_models/base.py

class ChatOpenAI(BaseChatModel):
    """OpenAI chat model."""

    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    api_key: Optional[str] = None  # or OPENAI_API_KEY env

    # Initialization validates and sets up client
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client = openai.OpenAI(api_key=self.api_key)
```

### Tool Initialization

```python
# libs/core/langchain_core/tools/base.py

class BaseTool(RunnableSerializable):
    """Base tool interface."""

    name: str
    description: str
    args_schema: Optional[Type[BaseModel]] = None

    @abstractmethod
    def _run(self, *args, **kwargs) -> str:
        """Sync execution."""

    async def _arun(self, *args, **kwargs) -> str:
        """Async execution (optional override)."""
```

### Prompt Template Initialization

```python
# libs/core/langchain_core/prompts/chat.py

class ChatPromptTemplate(BaseChatTemplate):
    """Chat prompt template."""

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[MessageLikeRepresentation],
    ) -> "ChatPromptTemplate":
        """Create from message list."""

    @classmethod
    def from_template(
        cls,
        template: str,
        **kwargs,
    ) -> "ChatPromptTemplate":
        """Create from single template string."""
```

---

## Callback Entry Points

```python
# libs/core/langchain_core/callbacks/base.py

class BaseCallbackHandler:
    """Base callback interface."""

    # LLM events
    def on_llm_start(self, serialized, prompts, **kwargs): ...
    def on_llm_end(self, response, **kwargs): ...
    def on_llm_error(self, error, **kwargs): ...

    # Chat model events
    def on_chat_model_start(self, serialized, messages, **kwargs): ...

    # Chain events
    def on_chain_start(self, serialized, inputs, **kwargs): ...
    def on_chain_end(self, outputs, **kwargs): ...

    # Tool events
    def on_tool_start(self, serialized, input_str, **kwargs): ...
    def on_tool_end(self, output, **kwargs): ...

    # Retriever events
    def on_retriever_start(self, serialized, query, **kwargs): ...
    def on_retriever_end(self, documents, **kwargs): ...
```

---

## File References

| Entry Point | File Location |
|-------------|---------------|
| Runnable.invoke | `libs/core/langchain_core/runnables/base.py:596` |
| RunnableConfig | `libs/core/langchain_core/runnables/config.py` |
| BaseChatModel._generate | `libs/core/langchain_core/language_models/chat_models.py` |
| ChatPromptTemplate.from_messages | `libs/core/langchain_core/prompts/chat.py` |
| BaseOutputParser.parse | `libs/core/langchain_core/output_parsers/base.py` |
| BaseTool._run | `libs/core/langchain_core/tools/base.py` |
| AgentExecutor.invoke | `libs/langchain/langchain_classic/agents/agent.py` |
| BaseCallbackHandler | `libs/core/langchain_core/callbacks/base.py` |

---

## Key Takeaways

1. **Multiple Entry Points**: Chọn package phù hợp với use case - `langchain-core` cho custom implementations, partner packages cho specific providers, `langchain-classic` cho legacy features

2. **Runnable.invoke() là Central Entry Point**: Mọi execution đều đi qua `invoke()` hoặc async variants (`ainvoke`, `batch`, `stream`)

3. **LCEL Composition**: Sử dụng `|` operator để compose chains, mỗi component là một `Runnable`

4. **Callback System**: Inject tracing/monitoring thông qua `RunnableConfig.callbacks`

5. **Configuration via RunnableConfig**: Truyền tags, metadata, callbacks, concurrency limits qua config object

6. **Async-First**: Mọi entry point đều có async variant để support high-performance applications
