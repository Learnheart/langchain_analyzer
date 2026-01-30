# Provider Abstraction Layer

## TL;DR

LangChain abstract LLM providers qua `BaseChatModel` (chat) và `BaseLLM` (text). Cả hai inherit từ `BaseLanguageModel` và implement `Runnable` interface. Partner packages (OpenAI, Anthropic, etc.) implement abstract methods `_generate()` và `_stream()`.

---

## Class Hierarchy

```mermaid
classDiagram
    class Runnable {
        <<interface>>
        +invoke()
        +ainvoke()
        +batch()
        +stream()
    }

    class BaseLanguageModel {
        +cache: BaseCache
        +callbacks: Callbacks
        +get_num_tokens()
        +get_token_ids()
    }

    class BaseChatModel {
        +rate_limiter: BaseRateLimiter
        +invoke(messages) AIMessage
        +_generate(messages) ChatResult
        +_stream(messages) Iterator
        +bind_tools()
        +with_structured_output()
    }

    class BaseLLM {
        +invoke(prompt) str
        +_generate(prompts) LLMResult
        +_stream(prompt) Iterator
    }

    class ChatOpenAI {
        +model: str
        +temperature: float
        +_generate()
    }

    class ChatAnthropic {
        +model: str
        +_generate()
    }

    Runnable <|-- BaseLanguageModel
    BaseLanguageModel <|-- BaseChatModel
    BaseLanguageModel <|-- BaseLLM
    BaseChatModel <|-- ChatOpenAI
    BaseChatModel <|-- ChatAnthropic
```

---

## BaseLanguageModel

Root abstraction for all language models:

```python
# libs/core/langchain_core/language_models/base.py

class BaseLanguageModel(RunnableSerializable[LanguageModelInput, LanguageModelOutputVar]):
    """Base class for all language models."""

    cache: BaseCache | bool | None = Field(default=None)
    """Cache for responses. True = global, BaseCache = custom."""

    verbose: bool = Field(default_factory=_get_verbosity, exclude=True)
    """Whether to print debug info."""

    callbacks: Callbacks = Field(default=None, exclude=True)
    """Callback handlers."""

    tags: list[str] | None = Field(default=None, exclude=True)
    """Tags for tracing."""

    metadata: dict[str, Any] | None = Field(default=None, exclude=True)
    """Metadata for tracing."""

    custom_get_token_ids: Callable[[str], list[int]] | None = Field(
        default=None, exclude=True
    )
    """Custom tokenizer function."""

    def get_num_tokens(self, text: str) -> int:
        """Count tokens in text."""
        # Default: GPT-2 tokenizer
        return len(self.get_token_ids(text))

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

---

## BaseChatModel

For chat/conversation models (message in, message out):

```python
# libs/core/langchain_core/language_models/chat_models.py

class BaseChatModel(BaseLanguageModel[AIMessage], ABC):
    """Base class for chat models."""

    rate_limiter: BaseRateLimiter | None = Field(default=None, exclude=True)
    """Rate limiter for API calls."""

    disable_streaming: bool | Literal["tool_calling"] = False
    """Disable streaming entirely or for tool calls."""

    @abstractmethod
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate response - MUST implement in subclass."""

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream response - optional override."""
        raise NotImplementedError

    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        """Execute model and return message."""
        # Handles: config merging, callbacks, caching, rate limiting
        ...

    def bind_tools(
        self,
        tools: Sequence[dict | type | Callable | BaseTool],
        *,
        tool_choice: str | dict | None = None,
        **kwargs,
    ) -> Runnable:
        """Bind tools for function calling."""
        raise NotImplementedError  # Subclass implements

    def with_structured_output(
        self,
        schema: dict | type,
        *,
        include_raw: bool = False,
        **kwargs,
    ) -> Runnable:
        """Get structured output matching schema."""
        # Uses bind_tools + output parser internally
        ...
```

---

## BaseLLM

For text completion models (string in, string out):

```python
# libs/core/langchain_core/language_models/llms.py

class BaseLLM(BaseLanguageModel[str], ABC):
    """Base class for text completion models."""

    @abstractmethod
    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate completions - MUST implement."""

    def _stream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        """Stream completion - optional override."""
        raise NotImplementedError

    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> str:
        """Execute and return string."""
        ...
```

---

## Partner Implementations

### ChatOpenAI

```python
# libs/partners/openai/langchain_openai/chat_models/base.py

class ChatOpenAI(BaseChatModel):
    """OpenAI chat model."""

    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int | None = None
    api_key: SecretStr | None = None
    organization: str | None = None
    timeout: float | None = None
    max_retries: int = 2

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Convert messages to OpenAI format
        message_dicts = [_convert_message_to_dict(m) for m in messages]

        # Call OpenAI API
        response = self.client.chat.completions.create(
            model=self.model,
            messages=message_dicts,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stop=stop,
            **kwargs,
        )

        # Convert response
        return self._create_chat_result(response)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[_convert_message_to_dict(m) for m in messages],
            stream=True,
            **kwargs,
        )

        for chunk in response:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=chunk.choices[0].delta.content or ""),
            )
```

### ChatAnthropic

```python
# libs/partners/anthropic/langchain_anthropic/chat_models.py

class ChatAnthropic(BaseChatModel):
    """Anthropic Claude chat model."""

    model: str = "claude-3-sonnet-20240229"
    max_tokens: int = 1024
    temperature: float | None = None
    api_key: SecretStr | None = None

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Convert to Anthropic format
        system, messages_formatted = _format_messages(messages)

        response = self._client.messages.create(
            model=self.model,
            messages=messages_formatted,
            system=system,
            max_tokens=self.max_tokens,
            **kwargs,
        )

        return self._create_chat_result(response)
```

---

## Execution Flow

```mermaid
sequenceDiagram
    participant App
    participant Model as BaseChatModel
    participant Cache
    participant RateLimiter
    participant API as Provider API

    App->>Model: invoke(messages)
    Model->>Model: Merge config, setup callbacks

    Model->>Cache: lookup(key)
    alt Cache Hit
        Cache-->>Model: Cached response
        Model-->>App: AIMessage
    else Cache Miss
        Model->>RateLimiter: acquire()
        RateLimiter-->>Model: OK
        Model->>Model: on_chat_model_start()
        Model->>API: _generate(messages)
        API-->>Model: ChatResult
        Model->>Cache: update(key, result)
        Model->>Model: on_chat_model_end()
        Model-->>App: AIMessage
    end
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseLanguageModel | `libs/core/langchain_core/language_models/base.py` |
| BaseChatModel | `libs/core/langchain_core/language_models/chat_models.py` |
| BaseLLM | `libs/core/langchain_core/language_models/llms.py` |
| ChatOpenAI | `libs/partners/openai/langchain_openai/chat_models/base.py` |
| ChatAnthropic | `libs/partners/anthropic/langchain_anthropic/chat_models.py` |

---

## Key Takeaways

1. **Two Model Types**: `BaseChatModel` (messages) vs `BaseLLM` (strings)

2. **Abstract Methods**: Subclasses implement `_generate()` and optionally `_stream()`

3. **Runnable Interface**: All models are composable via `invoke()`, `batch()`, `stream()`

4. **Built-in Features**: Caching, rate limiting, callbacks handled in base class

5. **Provider Isolation**: Each provider in separate package, depends only on core
