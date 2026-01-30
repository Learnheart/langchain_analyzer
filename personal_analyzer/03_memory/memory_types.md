# Các Loại Memory trong LangChain

## TL;DR

LangChain cung cấp 10+ memory types: từ simple **Buffer** (giữ toàn bộ history), **Window** (giữ N turns gần nhất), **TokenBuffer** (limit by tokens), đến complex như **Summary** (LLM summarization), **Entity** (extract và track entities), và **VectorStore** (semantic retrieval). Tất cả đều implement `BaseMemory` interface với `load_memory_variables()` và `save_context()`.

---

## Memory Type Hierarchy

```mermaid
classDiagram
    class BaseMemory {
        <<abstract>>
        +memory_variables: list[str]
        +load_memory_variables(inputs) dict
        +save_context(inputs, outputs)
        +clear()
    }

    class BaseChatMemory {
        +chat_memory: BaseChatMessageHistory
        +return_messages: bool
        +input_key: str
        +output_key: str
    }

    class ConversationBufferMemory {
        +buffer_as_str
        +buffer_as_messages
    }

    class ConversationBufferWindowMemory {
        +k: int = 5
    }

    class ConversationTokenBufferMemory {
        +max_token_limit: int = 2000
        +llm: BaseLanguageModel
    }

    class ConversationSummaryMemory {
        +buffer: str
        +llm: BaseLanguageModel
    }

    class ConversationSummaryBufferMemory {
        +moving_summary_buffer: str
        +max_token_limit: int = 2000
    }

    class ConversationEntityMemory {
        +entity_store: BaseEntityStore
        +entity_cache: list[str]
        +k: int = 3
    }

    class VectorStoreRetrieverMemory {
        +retriever: VectorStoreRetriever
    }

    BaseMemory <|-- BaseChatMemory
    BaseMemory <|-- SimpleMemory
    BaseMemory <|-- VectorStoreRetrieverMemory
    BaseMemory <|-- CombinedMemory

    BaseChatMemory <|-- ConversationBufferMemory
    BaseChatMemory <|-- ConversationBufferWindowMemory
    BaseChatMemory <|-- ConversationTokenBufferMemory
    BaseChatMemory <|-- ConversationSummaryMemory
    BaseChatMemory <|-- ConversationSummaryBufferMemory
    BaseChatMemory <|-- ConversationEntityMemory
```

---

## Base Memory Interface

```python
# libs/langchain/langchain_classic/base_memory.py

class BaseMemory(Serializable, ABC):
    """Abstract base class for memory."""

    class Config:
        arbitrary_types_allowed = True

    @property
    @abstractmethod
    def memory_variables(self) -> list[str]:
        """Keys that this memory contributes to chain inputs."""

    @abstractmethod
    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return memory variables for chain context."""

    @abstractmethod
    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Save context from this conversation turn."""

    def clear(self) -> None:
        """Clear memory contents."""

    # Async variants
    async def aload_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return await run_in_executor(None, self.load_memory_variables, inputs)

    async def asave_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        return await run_in_executor(None, self.save_context, inputs, outputs)
```

---

## 1. ConversationBufferMemory

**Mục đích:** Lưu toàn bộ conversation history, không giới hạn.

```python
# libs/langchain/langchain_classic/memory/buffer.py

class ConversationBufferMemory(BaseChatMemory):
    """Buffer for storing conversation memory."""

    human_prefix: str = "Human"
    ai_prefix: str = "AI"
    memory_key: str = "history"

    @property
    def buffer(self) -> Any:
        """Return buffer content."""
        if self.return_messages:
            return self.buffer_as_messages
        else:
            return self.buffer_as_str

    @property
    def buffer_as_str(self) -> str:
        """Format messages as string."""
        return get_buffer_string(
            self.chat_memory.messages,
            human_prefix=self.human_prefix,
            ai_prefix=self.ai_prefix,
        )

    @property
    def buffer_as_messages(self) -> list[BaseMessage]:
        """Return raw message list."""
        return self.chat_memory.messages

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return history buffer."""
        return {self.memory_key: self.buffer}
```

**Use Case:** Chat applications cần full history, context window không là vấn đề.

**Example:**

```python
from langchain_classic.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
memory.save_context({"input": "Hi"}, {"output": "Hello!"})
memory.save_context({"input": "How are you?"}, {"output": "I'm doing well!"})

print(memory.load_memory_variables({}))
# {'history': 'Human: Hi\nAI: Hello!\nHuman: How are you?\nAI: I'm doing well!'}
```

---

## 2. ConversationBufferWindowMemory

**Mục đích:** Giữ chỉ `k` turns gần nhất.

```python
# libs/langchain/langchain_classic/memory/buffer_window.py

class ConversationBufferWindowMemory(BaseChatMemory):
    """Buffer for last k interactions."""

    human_prefix: str = "Human"
    ai_prefix: str = "AI"
    memory_key: str = "history"
    k: int = 5  # Number of message pairs to keep

    @property
    def buffer(self) -> list[BaseMessage] | str:
        """Return windowed buffer content."""
        return (
            self.buffer_as_messages
            if self.return_messages
            else self.buffer_as_str
        )

    @property
    def buffer_as_messages(self) -> list[BaseMessage]:
        """Windowed message list."""
        return self.chat_memory.messages[-self.k * 2 :]  # k pairs = 2k messages

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {self.memory_key: self.buffer}
```

**Use Case:** Khi muốn fixed context window, không cần LLM token counting.

**Example:**

```python
memory = ConversationBufferWindowMemory(k=2)  # Keep last 2 turns
# After 5 turns, only last 2 are kept
```

---

## 3. ConversationTokenBufferMemory

**Mục đích:** Limit history by token count, sử dụng LLM để count.

```python
# libs/langchain/langchain_classic/memory/token_buffer.py

class ConversationTokenBufferMemory(BaseChatMemory):
    """Buffer with token-based limiting."""

    llm: BaseLanguageModel
    """LLM for token counting."""

    max_token_limit: int = 2000
    """Maximum tokens to keep."""

    memory_key: str = "history"

    @property
    def buffer(self) -> list[BaseMessage] | str:
        return self.chat_memory.messages if self.return_messages else buffer_str

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Save and prune to token limit."""
        super().save_context(inputs, outputs)

        # Prune if over limit
        buffer = self.chat_memory.messages
        curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

        if curr_buffer_length > self.max_token_limit:
            while curr_buffer_length > self.max_token_limit:
                buffer.pop(0)  # Remove oldest message
                curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)
```

**Use Case:** Precise token management cho models có strict limits.

**Example:**

```python
from langchain_openai import ChatOpenAI

memory = ConversationTokenBufferMemory(
    llm=ChatOpenAI(),
    max_token_limit=1000,
)
```

---

## 4. ConversationSummaryMemory

**Mục đích:** Sử dụng LLM để summarize conversation progressively.

```python
# libs/langchain/langchain_classic/memory/summary.py

class ConversationSummaryMemory(BaseChatMemory, SummarizerMixin):
    """Memory that summarizes conversation over time."""

    buffer: str = ""
    """Running summary of conversation."""

    llm: BaseLanguageModel
    """LLM for summarization."""

    prompt: BasePromptTemplate = SUMMARY_PROMPT
    """Prompt for summarization."""

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Save context and update summary."""
        super().save_context(inputs, outputs)

        # Get new messages
        new_lines = get_buffer_string(
            self.chat_memory.messages[-2:],  # Last human + AI turn
            human_prefix=self.human_prefix,
            ai_prefix=self.ai_prefix,
        )

        # Update summary
        self.buffer = self.predict_new_summary(
            self.chat_memory.messages[-2:],
            self.buffer,
        )

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {self.memory_key: self.buffer}
```

**Summary Prompt:**

```python
# libs/langchain/langchain_classic/memory/prompt.py

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["summary", "new_lines"],
    template="""Progressively summarize the lines of conversation provided,
adding onto the previous summary returning a new summary.

EXAMPLE
Current summary:
The human asks what the AI thinks of artificial intelligence.
The AI thinks artificial intelligence is a force for good.

New lines of conversation:
Human: Why do you think artificial intelligence is a force for good?
AI: Because artificial intelligence will help humans reach their full potential.

New summary:
The human asks what the AI thinks of artificial intelligence.
The AI thinks artificial intelligence is a force for good because it will
help humans reach their full potential.
END OF EXAMPLE

Current summary:
{summary}

New lines of conversation:
{new_lines}

New summary:"""
)
```

**Use Case:** Long conversations where full history không fit trong context.

---

## 5. ConversationSummaryBufferMemory

**Mục đích:** Hybrid - giữ recent messages + summary của older messages.

```python
# libs/langchain/langchain_classic/memory/summary_buffer.py

class ConversationSummaryBufferMemory(BaseChatMemory, SummarizerMixin):
    """Memory with summary + recent buffer."""

    moving_summary_buffer: str = ""
    """Summary of pruned messages."""

    max_token_limit: int = 2000
    """Token limit before pruning."""

    llm: BaseLanguageModel

    @property
    def buffer(self) -> list[BaseMessage]:
        return self.chat_memory.messages

    def prune(self) -> None:
        """Prune buffer when over token limit."""
        buffer = self.chat_memory.messages
        curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

        if curr_buffer_length > self.max_token_limit:
            pruned_memory = []
            while curr_buffer_length > self.max_token_limit:
                pruned_memory.append(buffer.pop(0))
                curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

            # Summarize pruned messages
            self.moving_summary_buffer = self.predict_new_summary(
                pruned_memory,
                self.moving_summary_buffer,
            )

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        super().save_context(inputs, outputs)
        self.prune()

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        buffer = self.buffer
        if self.moving_summary_buffer:
            # Prepend summary to recent messages
            first_messages = [
                SystemMessage(content=self.moving_summary_buffer)
            ]
            buffer = first_messages + buffer
        # ... format and return
```

**Use Case:** Best of both worlds - preserves recent detail + historical context.

---

## 6. ConversationEntityMemory

**Mục đích:** Track và update entities mentioned in conversation.

```python
# libs/langchain/langchain_classic/memory/entity.py

class ConversationEntityMemory(BaseChatMemory):
    """Memory that extracts and stores entity information."""

    llm: BaseLanguageModel
    """LLM for entity extraction."""

    entity_store: BaseEntityStore = Field(default_factory=InMemoryEntityStore)
    """Storage for entity summaries."""

    entity_cache: list[str] = []
    """Recently mentioned entities."""

    k: int = 3
    """Number of recent turns for entity extraction."""

    chat_history_key: str = "history"
    entity_extraction_prompt: BasePromptTemplate = ENTITY_EXTRACTION_PROMPT
    entity_summarization_prompt: BasePromptTemplate = ENTITY_SUMMARIZATION_PROMPT

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Load entity summaries and history."""
        # Extract entities from recent input
        chain = LLMChain(llm=self.llm, prompt=self.entity_extraction_prompt)
        output = chain.predict(
            history=buffer_string,
            input=inputs[self.input_key],
        )
        entities = [w.strip() for w in output.split(",")]

        # Update entity cache
        self.entity_cache = entities

        # Load entity summaries
        entity_summaries = {}
        for entity in entities:
            entity_summaries[entity] = self.entity_store.get(entity, "")

        return {
            self.chat_history_key: buffer,
            "entities": entity_summaries,
        }

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Save and update entity summaries."""
        super().save_context(inputs, outputs)

        # Update summaries for each cached entity
        for entity in self.entity_cache:
            existing = self.entity_store.get(entity, "")
            chain = LLMChain(llm=self.llm, prompt=self.entity_summarization_prompt)
            output = chain.predict(
                summary=existing,
                entity=entity,
                history=buffer_string,
                input=inputs[self.input_key],
            )
            self.entity_store.set(entity, output.strip())
```

**Entity Stores:**

| Store | Backend | Features |
|-------|---------|----------|
| `InMemoryEntityStore` | dict | Simple, no persistence |
| `RedisEntityStore` | Redis | TTL support, persistence |
| `SQLiteEntityStore` | SQLite | File-based persistence |
| `UpstashRedisEntityStore` | Upstash | Serverless Redis |

**Use Case:** Long conversations về specific people, places, or topics.

---

## 7. VectorStoreRetrieverMemory

**Mục đích:** Store messages in vector DB, retrieve by semantic similarity.

```python
# libs/langchain/langchain_classic/memory/vectorstore.py

class VectorStoreRetrieverMemory(BaseMemory):
    """Memory backed by vector store for semantic retrieval."""

    retriever: VectorStoreRetriever
    """Vector store retriever."""

    memory_key: str = "history"
    input_key: Optional[str] = None
    return_docs: bool = False

    @property
    def memory_variables(self) -> list[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Retrieve relevant past interactions."""
        input_key = self._get_prompt_input_key(inputs)
        query = inputs[input_key]

        # Semantic search
        docs = self.retriever.invoke(query)

        return self._documents_to_memory_variables(docs)

    def _documents_to_memory_variables(
        self,
        docs: list[Document]
    ) -> dict[str, list[Document] | str]:
        if self.return_docs:
            return {self.memory_key: docs}
        else:
            # Concatenate document contents
            return {self.memory_key: "\n".join([d.page_content for d in docs])}

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Store conversation turn in vector store."""
        documents = self._form_documents(inputs, outputs)
        self.retriever.add_documents(documents)
```

**Use Case:** Long-term memory với semantic retrieval, useful cho background context.

---

## 8. Supporting Memory Types

### SimpleMemory

```python
# libs/langchain/langchain_classic/memory/simple.py

class SimpleMemory(BaseMemory):
    """Immutable memory for static context."""

    memories: dict[str, str] = {}

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, str]:
        return self.memories

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        pass  # No-op - values never change
```

### CombinedMemory

```python
# libs/langchain/langchain_classic/memory/combined.py

class CombinedMemory(BaseMemory):
    """Combine multiple memory instances."""

    memories: list[BaseMemory]

    @property
    def memory_variables(self) -> list[str]:
        return [var for memory in self.memories for var in memory.memory_variables]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, str]:
        memory_data = {}
        for memory in self.memories:
            data = memory.load_memory_variables(inputs)
            memory_data.update(data)
        return memory_data

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        for memory in self.memories:
            memory.save_context(inputs, outputs)
```

### ReadOnlySharedMemory

```python
# libs/langchain/langchain_classic/memory/readonly.py

class ReadOnlySharedMemory(BaseMemory):
    """Read-only wrapper for shared memory."""

    memory: BaseMemory

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, str]:
        return self.memory.load_memory_variables(inputs)

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        pass  # No-op - read only

    def clear(self) -> None:
        pass  # No-op - read only
```

---

## Memory Selection Guide

```mermaid
graph TD
    START[Chọn Memory Type] --> Q1{Context limit<br/>quan trọng?}

    Q1 -->|No| BUFFER[ConversationBufferMemory]
    Q1 -->|Yes| Q2{Cần precise<br/>token control?}

    Q2 -->|Yes| TOKEN[ConversationTokenBufferMemory]
    Q2 -->|No - fixed window| WINDOW[ConversationBufferWindowMemory]
    Q2 -->|Summary| Q3{Cần recent<br/>detail?}

    Q3 -->|Yes| SUMBUF[ConversationSummaryBufferMemory]
    Q3 -->|No| SUMMARY[ConversationSummaryMemory]

    Q1 -->|Entity tracking| ENTITY[ConversationEntityMemory]
    Q1 -->|Semantic search| VECTOR[VectorStoreRetrieverMemory]
    Q1 -->|Multiple needs| COMBINED[CombinedMemory]

    style BUFFER fill:#c8e6c9
    style TOKEN fill:#c8e6c9
    style WINDOW fill:#c8e6c9
    style SUMMARY fill:#fff3e0
    style SUMBUF fill:#fff3e0
    style ENTITY fill:#e3f2fd
    style VECTOR fill:#e3f2fd
```

---

## File References

| Memory Type | File Path |
|-------------|-----------|
| BaseMemory | `libs/langchain/langchain_classic/base_memory.py` |
| ConversationBufferMemory | `libs/langchain/langchain_classic/memory/buffer.py` |
| ConversationBufferWindowMemory | `libs/langchain/langchain_classic/memory/buffer_window.py` |
| ConversationTokenBufferMemory | `libs/langchain/langchain_classic/memory/token_buffer.py` |
| ConversationSummaryMemory | `libs/langchain/langchain_classic/memory/summary.py` |
| ConversationSummaryBufferMemory | `libs/langchain/langchain_classic/memory/summary_buffer.py` |
| ConversationEntityMemory | `libs/langchain/langchain_classic/memory/entity.py` |
| VectorStoreRetrieverMemory | `libs/langchain/langchain_classic/memory/vectorstore.py` |
| Prompts | `libs/langchain/langchain_classic/memory/prompt.py` |

---

## Key Takeaways

1. **BaseMemory Interface**: Tất cả memory types implement `load_memory_variables()` và `save_context()`

2. **Buffer Types**: Simple (full), Window (k turns), Token (limit by tokens) - no LLM calls for storage

3. **Summary Types**: Use LLM để compress history - better for long conversations

4. **Entity Memory**: Extract và track named entities - good for multi-topic conversations

5. **Vector Memory**: Semantic retrieval - best for background context và long-term recall

6. **Combined Memory**: Mix multiple types cho complex needs

7. **Deprecation Warning**: Legacy memory system deprecated, migrate to `RunnableWithMessageHistory`
