# Xử Lý Context Window Limit

## TL;DR

LangChain cung cấp multiple strategies để handle context window limits: **Token counting** với LLM's `get_num_tokens_from_messages()`, **Pruning** (remove oldest messages), **Summarization** (compress older history), và **Windowing** (keep only recent N turns). `ConversationSummaryBufferMemory` kết hợp cả pruning và summarization cho best results.

---

## Context Window Problem

```mermaid
graph TB
    subgraph "Problem"
        CONV[Long Conversation] --> TOKENS[Many Tokens]
        TOKENS --> EXCEED[Exceeds Model Limit]
        EXCEED --> ERROR[Context Length Error]
    end

    subgraph "Solutions"
        WINDOW[Windowing<br/>Keep last N turns]
        PRUNE[Pruning<br/>Remove oldest]
        SUMMARY[Summarization<br/>Compress history]
        HYBRID[Hybrid<br/>Summary + Recent]
        SEMANTIC[Semantic<br/>Retrieve relevant]
    end

    ERROR -.-> WINDOW
    ERROR -.-> PRUNE
    ERROR -.-> SUMMARY
    ERROR -.-> HYBRID
    ERROR -.-> SEMANTIC
```

---

## Token Counting

### Using LLM's Token Counter

```python
# libs/langchain/langchain_classic/memory/token_buffer.py

class ConversationTokenBufferMemory(BaseChatMemory):
    llm: BaseLanguageModel
    max_token_limit: int = 2000

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Save and prune based on token count."""
        super().save_context(inputs, outputs)

        buffer = self.chat_memory.messages
        # Use LLM's token counter
        curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

        if curr_buffer_length > self.max_token_limit:
            # Prune oldest messages
            while curr_buffer_length > self.max_token_limit:
                buffer.pop(0)
                curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)
```

### Token Counting Methods

```python
# libs/core/langchain_core/language_models/base.py

class BaseLanguageModel:
    def get_num_tokens(self, text: str) -> int:
        """Count tokens in text string."""
        # Default: character-based approximation
        return len(text) // 4

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage]
    ) -> int:
        """Count tokens in message list."""
        return sum(
            self.get_num_tokens(get_buffer_string([m]))
            for m in messages
        )
```

**OpenAI-specific (tiktoken):**

```python
# libs/partners/openai/langchain_openai/chat_models/base.py

class ChatOpenAI(BaseChatModel):
    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage]
    ) -> int:
        """Accurate token count using tiktoken."""
        import tiktoken

        encoding = tiktoken.encoding_for_model(self.model_name)
        num_tokens = 0

        for message in messages:
            # Message overhead
            num_tokens += 4  # <im_start>{role}\n{content}<im_end>\n
            num_tokens += encoding.encode(message.content)

        num_tokens += 2  # Assistant priming
        return num_tokens
```

---

## Strategy 1: Simple Windowing

Keep only last `k` message pairs:

```python
# libs/langchain/langchain_classic/memory/buffer_window.py

class ConversationBufferWindowMemory(BaseChatMemory):
    k: int = 5  # Number of message pairs to keep

    @property
    def buffer_as_messages(self) -> list[BaseMessage]:
        """Return windowed messages."""
        # k pairs = 2k messages (human + AI)
        return self.chat_memory.messages[-self.k * 2 :]
```

**Pros:**
- Simple, no LLM calls
- Predictable memory usage
- Fast

**Cons:**
- Loses older context entirely
- Fixed window doesn't adapt to message length

---

## Strategy 2: Token-Based Pruning

Remove oldest messages until under token limit:

```python
# libs/langchain/langchain_classic/memory/token_buffer.py

class ConversationTokenBufferMemory(BaseChatMemory):
    llm: BaseLanguageModel
    max_token_limit: int = 2000

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        super().save_context(inputs, outputs)

        buffer = self.chat_memory.messages
        curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

        # FIFO pruning
        if curr_buffer_length > self.max_token_limit:
            pruned_memory = []
            while curr_buffer_length > self.max_token_limit:
                pruned_memory.append(buffer.pop(0))
                curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)
```

**Pruning Algorithm:**

```mermaid
graph TD
    START[save_context] --> COUNT[Count current tokens]
    COUNT --> CHECK{tokens > limit?}
    CHECK -->|No| DONE[Done]
    CHECK -->|Yes| REMOVE[Remove oldest message]
    REMOVE --> RECOUNT[Recount tokens]
    RECOUNT --> CHECK
```

**Pros:**
- Precise token management
- Adapts to message length

**Cons:**
- Requires LLM for counting
- Still loses older context

---

## Strategy 3: Progressive Summarization

Summarize entire conversation progressively:

```python
# libs/langchain/langchain_classic/memory/summary.py

class ConversationSummaryMemory(BaseChatMemory, SummarizerMixin):
    llm: BaseLanguageModel
    buffer: str = ""  # Running summary
    prompt: BasePromptTemplate = SUMMARY_PROMPT

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        super().save_context(inputs, outputs)

        # Get new messages
        new_lines = get_buffer_string(
            self.chat_memory.messages[-2:],
            human_prefix=self.human_prefix,
            ai_prefix=self.ai_prefix,
        )

        # Update summary with new content
        self.buffer = self.predict_new_summary(
            self.chat_memory.messages[-2:],
            self.buffer,
        )

    def predict_new_summary(
        self,
        messages: list[BaseMessage],
        existing_summary: str,
    ) -> str:
        """Use LLM to generate new summary."""
        new_lines = get_buffer_string(messages)
        chain = LLMChain(llm=self.llm, prompt=self.prompt)
        return chain.predict(
            summary=existing_summary,
            new_lines=new_lines,
        )
```

**Summary Prompt:**

```python
SUMMARY_PROMPT = PromptTemplate(
    template="""Progressively summarize the lines of conversation provided,
adding onto the previous summary returning a new summary.

Current summary:
{summary}

New lines of conversation:
{new_lines}

New summary:"""
)
```

**Pros:**
- Preserves key information from entire conversation
- Constant memory footprint

**Cons:**
- LLM call on every turn
- May lose important details
- Latency overhead

---

## Strategy 4: Hybrid (Summary + Buffer)

Best of both worlds - summary for old context, buffer for recent:

```python
# libs/langchain/langchain_classic/memory/summary_buffer.py

class ConversationSummaryBufferMemory(BaseChatMemory, SummarizerMixin):
    llm: BaseLanguageModel
    moving_summary_buffer: str = ""  # Summary of old messages
    max_token_limit: int = 2000

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        super().save_context(inputs, outputs)
        self.prune()

    def prune(self) -> None:
        """Prune buffer, moving overflow to summary."""
        buffer = self.chat_memory.messages
        curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

        if curr_buffer_length > self.max_token_limit:
            # Collect messages to summarize
            pruned_memory = []
            while curr_buffer_length > self.max_token_limit:
                pruned_memory.append(buffer.pop(0))
                curr_buffer_length = self.llm.get_num_tokens_from_messages(buffer)

            # Summarize pruned messages into moving summary
            self.moving_summary_buffer = self.predict_new_summary(
                pruned_memory,
                self.moving_summary_buffer,
            )

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return summary + recent messages."""
        buffer = self.buffer

        if self.moving_summary_buffer:
            # Prepend summary
            first_messages = [
                SystemMessage(content=self.moving_summary_buffer)
            ]
            buffer = first_messages + buffer

        return {self.memory_key: buffer}
```

**Memory Structure:**

```
┌─────────────────────────────────────────────────────┐
│                    Context Window                   │
├─────────────────────┬───────────────────────────────┤
│   Summary of Old    │      Recent Messages          │
│   Conversations     │    (within token limit)       │
│                     │                               │
│   "Previously..."   │   Human: Current question     │
│                     │   AI: Recent response         │
│                     │   Human: Follow-up            │
└─────────────────────┴───────────────────────────────┘
```

**Pros:**
- Preserves both historical context và recent detail
- Only summarizes when needed
- Efficient token usage

**Cons:**
- More complex implementation
- Summarization overhead when pruning

---

## Strategy 5: Semantic Retrieval

Retrieve relevant past interactions based on current query:

```python
# libs/langchain/langchain_classic/memory/vectorstore.py

class VectorStoreRetrieverMemory(BaseMemory):
    retriever: VectorStoreRetriever

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        query = inputs[self.input_key]
        # Semantic search
        docs = self.retriever.invoke(query)
        return {self.memory_key: docs}

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        # Store each turn as document
        documents = self._form_documents(inputs, outputs)
        self.retriever.add_documents(documents)
```

**Pros:**
- Retrieves only relevant context
- Scales to very long conversations
- No summarization needed

**Cons:**
- May miss sequential context
- Requires embedding model
- Vector store setup

---

## Strategy Comparison

```mermaid
graph LR
    subgraph "Simple"
        WINDOW[Window<br/>Fast, loses history]
    end

    subgraph "Token-Aware"
        PRUNE[Token Prune<br/>Precise, loses history]
    end

    subgraph "Preserves Context"
        SUMMARY[Summary<br/>Compress all]
        HYBRID[Hybrid<br/>Summary + Recent]
        SEMANTIC[Semantic<br/>Retrieve relevant]
    end

    WINDOW -->|"Need token control"| PRUNE
    PRUNE -->|"Need old context"| SUMMARY
    SUMMARY -->|"Need recent detail"| HYBRID
    HYBRID -->|"Very long history"| SEMANTIC
```

| Strategy | Token Control | Preserves History | LLM Calls | Complexity |
|----------|--------------|-------------------|-----------|------------|
| Window | Fixed N | None | 0 | Low |
| Token Prune | Exact | None | Count only | Medium |
| Summary | Constant | Summarized | Every turn | Medium |
| Hybrid | Exact | Summary + Recent | When pruning | High |
| Semantic | Top-K docs | Relevant only | Embedding | High |

---

## Best Practices

### 1. Choose Based on Use Case

```python
# Short conversations, fast response
memory = ConversationBufferWindowMemory(k=5)

# Token-critical applications
memory = ConversationTokenBufferMemory(
    llm=llm,
    max_token_limit=3000,
)

# Long conversations, need context
memory = ConversationSummaryBufferMemory(
    llm=llm,
    max_token_limit=2000,
)

# Very long history, semantic relevance
memory = VectorStoreRetrieverMemory(
    retriever=vectorstore.as_retriever(k=5),
)
```

### 2. Leave Room for Response

```python
# Model has 8k context
# Leave room for: system prompt + response
max_memory_tokens = 8000 - 1000 - 2000  # = 5000 for memory

memory = ConversationTokenBufferMemory(
    llm=llm,
    max_token_limit=5000,
)
```

### 3. Monitor Token Usage

```python
class TokenMonitoringMemory(ConversationTokenBufferMemory):
    def save_context(self, inputs, outputs):
        super().save_context(inputs, outputs)

        tokens = self.llm.get_num_tokens_from_messages(
            self.chat_memory.messages
        )
        print(f"Memory tokens: {tokens}/{self.max_token_limit}")
```

---

## File References

| Component | File Path |
|-----------|-----------|
| Token counting | `libs/core/langchain_core/language_models/base.py` |
| Window memory | `libs/langchain/langchain_classic/memory/buffer_window.py` |
| Token buffer | `libs/langchain/langchain_classic/memory/token_buffer.py` |
| Summary memory | `libs/langchain/langchain_classic/memory/summary.py` |
| Summary buffer | `libs/langchain/langchain_classic/memory/summary_buffer.py` |
| Vector memory | `libs/langchain/langchain_classic/memory/vectorstore.py` |
| OpenAI tiktoken | `libs/partners/openai/langchain_openai/chat_models/base.py` |

---

## Key Takeaways

1. **Multiple Strategies**: Window, Prune, Summarize, Hybrid, Semantic - each has tradeoffs

2. **Token Counting**: Use LLM's `get_num_tokens_from_messages()` for accurate counts

3. **FIFO Pruning**: Oldest messages removed first when limit exceeded

4. **Summary Buffer Best**: Combines summary of old + recent messages for balanced context

5. **Leave Headroom**: Don't fill entire context window - leave room for response

6. **Semantic for Scale**: Vector retrieval best for very long conversations

7. **Monitor Usage**: Track token usage to catch issues early
