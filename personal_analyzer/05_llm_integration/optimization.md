# Optimization: Caching, Streaming, Rate Limiting

## TL;DR

LangChain cung cấp built-in optimization: **Caching** (avoid duplicate API calls), **Streaming** (token-by-token output), và **Rate Limiting** (respect API limits). All optimizations integrated into base model classes.

---

## Caching System

### BaseCache Interface

```python
# libs/core/langchain_core/caches.py

class BaseCache(ABC):
    """Abstract base for LLM response caching."""

    @abstractmethod
    def lookup(
        self,
        prompt: str,
        llm_string: str,
    ) -> RETURN_VAL_TYPE | None:
        """Look up response in cache."""

    @abstractmethod
    def update(
        self,
        prompt: str,
        llm_string: str,
        return_val: RETURN_VAL_TYPE,
    ) -> None:
        """Store response in cache."""

    async def alookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        return await run_in_executor(None, self.lookup, prompt, llm_string)

    async def aupdate(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        return await run_in_executor(None, self.update, prompt, llm_string, return_val)
```

### InMemoryCache

```python
# libs/core/langchain_core/caches.py:155-200

class InMemoryCache(BaseCache):
    """Simple in-memory LRU cache."""

    def __init__(self, *, maxsize: int | None = None):
        self._cache: dict[tuple[str, str], RETURN_VAL_TYPE] = {}
        self._maxsize = maxsize

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        key = (prompt, llm_string)
        return self._cache.get(key)

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        key = (prompt, llm_string)

        # LRU eviction
        if self._maxsize and len(self._cache) >= self._maxsize:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[key] = return_val

    def clear(self) -> None:
        self._cache = {}
```

### Cache Usage

```python
from langchain_core.caches import InMemoryCache
from langchain_openai import ChatOpenAI

# Per-model cache
model = ChatOpenAI(
    model="gpt-4",
    cache=InMemoryCache(maxsize=100),
)

# First call - API request
response1 = model.invoke("What is AI?")  # ~500ms

# Second call - cache hit
response2 = model.invoke("What is AI?")  # ~0ms

# Different input - API request
response3 = model.invoke("What is ML?")  # ~500ms
```

### Cache Key Generation

```python
# Cache key = (prompt_serialization, llm_config_string)

def _llm_string(self) -> str:
    """Generate unique string for LLM configuration."""
    params = {
        "model": self.model,
        "temperature": self.temperature,
        "max_tokens": self.max_tokens,
        "stop": self.stop,
        # ... other relevant params
    }
    return str(sorted(params.items()))
```

---

## Streaming

### Stream Detection

```python
# libs/core/langchain_core/language_models/chat_models.py:439-477

def _should_stream(
    self,
    *,
    async_api: bool,
    run_manager: CallbackManagerForLLMRun | None = None,
    **kwargs,
) -> bool:
    """Determine if streaming should be used."""

    # Check if _stream implemented
    sync_not_implemented = type(self)._stream == BaseChatModel._stream
    if async_api:
        async_not_implemented = type(self)._astream == BaseChatModel._astream
        not_implemented = async_not_implemented and sync_not_implemented
    else:
        not_implemented = sync_not_implemented

    if not_implemented:
        return False

    # Check instance-level disable
    if self.disable_streaming is True:
        return False
    if self.disable_streaming == "tool_calling" and kwargs.get("tools"):
        return False

    # Check runtime override
    if "stream" in kwargs:
        return bool(kwargs["stream"])

    # Check for streaming callbacks
    if run_manager:
        handlers = run_manager.handlers
        return any(
            isinstance(h, _StreamingCallbackHandler)
            for h in handlers
        )

    return False
```

### Streaming Interface

```python
# Using stream()
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4")

for chunk in model.stream("Tell me a story"):
    print(chunk.content, end="", flush=True)
    # Tokens appear one by one

# Async streaming
async for chunk in model.astream("Tell me a story"):
    print(chunk.content, end="", flush=True)
```

### Stream with Parsers

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()
chain = prompt | model | parser

# Stream partial JSON
for partial in chain.stream({"input": "List colors"}):
    print(partial)
    # {"colors": ["red"]}
    # {"colors": ["red", "blue"]}
    # ...
```

### astream_events()

```python
# Stream all events from chain execution
async for event in chain.astream_events(
    {"input": "Hello"},
    version="v2",
):
    if event["event"] == "on_chat_model_stream":
        print(event["data"]["chunk"].content, end="")
    elif event["event"] == "on_tool_start":
        print(f"\n[Tool: {event['name']}]")
```

---

## Rate Limiting

### BaseRateLimiter Interface

```python
# libs/core/langchain_core/rate_limiters.py

class BaseRateLimiter(ABC):
    """Abstract base for rate limiting."""

    @abstractmethod
    def acquire(self, *, blocking: bool = True) -> bool:
        """Acquire permission for a request.

        Args:
            blocking: If True, block until available. If False, return immediately.

        Returns:
            True if acquired, False if non-blocking and unavailable.
        """

    @abstractmethod
    async def aacquire(self, *, blocking: bool = True) -> bool:
        """Async version of acquire."""
```

### InMemoryRateLimiter

```python
# libs/core/langchain_core/rate_limiters.py

class InMemoryRateLimiter(BaseRateLimiter):
    """Token bucket rate limiter."""

    def __init__(
        self,
        requests_per_second: float = 1,
        check_every_n_seconds: float = 0.1,
        max_bucket_size: float = 1,
    ):
        self.requests_per_second = requests_per_second
        self.check_every_n_seconds = check_every_n_seconds
        self.max_bucket_size = max_bucket_size
        self.available_tokens = max_bucket_size
        self.last_update = time.time()

    def _refill(self) -> None:
        """Refill tokens based on time elapsed."""
        now = time.time()
        elapsed = now - self.last_update
        new_tokens = elapsed * self.requests_per_second
        self.available_tokens = min(
            self.max_bucket_size,
            self.available_tokens + new_tokens,
        )
        self.last_update = now

    def acquire(self, *, blocking: bool = True) -> bool:
        while True:
            self._refill()

            if self.available_tokens >= 1:
                self.available_tokens -= 1
                return True

            if not blocking:
                return False

            time.sleep(self.check_every_n_seconds)
```

### Rate Limiter Usage

```python
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI

# 2 requests per second max
limiter = InMemoryRateLimiter(
    requests_per_second=2,
    max_bucket_size=5,  # Allow burst of 5
)

model = ChatOpenAI(
    model="gpt-4",
    rate_limiter=limiter,
)

# Requests automatically throttled
for i in range(10):
    response = model.invoke(f"Question {i}")
    # ~500ms between requests to stay under limit
```

### Rate Limiter in Execution Flow

```python
# libs/core/langchain_core/language_models/chat_models.py:1173-1174

def _generate_with_cache(self, messages, stop, run_manager, **kwargs):
    # 1. Check cache first
    cached = self._check_cache(messages, stop, **kwargs)
    if cached:
        return cached  # No rate limiting for cache hits

    # 2. Apply rate limiter ONLY for actual API calls
    if self.rate_limiter:
        self.rate_limiter.acquire(blocking=True)

    # 3. Make API call
    result = self._generate(messages, stop, run_manager, **kwargs)

    # 4. Update cache
    self._update_cache(messages, stop, result, **kwargs)

    return result
```

---

## Best Practices

### Combine Optimizations

```python
from langchain_core.caches import InMemoryCache
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4",
    cache=InMemoryCache(maxsize=1000),  # Cache responses
    rate_limiter=InMemoryRateLimiter(
        requests_per_second=10,
        max_bucket_size=20,
    ),
    streaming=True,  # Enable streaming
)
```

### Production Cache (Redis)

```python
from langchain_community.cache import RedisCache

model = ChatOpenAI(
    model="gpt-4",
    cache=RedisCache(redis_url="redis://localhost:6379"),
)
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseCache | `libs/core/langchain_core/caches.py` |
| InMemoryCache | `libs/core/langchain_core/caches.py:155-200` |
| BaseRateLimiter | `libs/core/langchain_core/rate_limiters.py` |
| Streaming detection | `libs/core/langchain_core/language_models/chat_models.py:439-477` |
| Cache integration | `libs/core/langchain_core/language_models/chat_models.py:1136-1260` |

---

## Key Takeaways

1. **Caching**: Avoid duplicate API calls, key = (prompt, llm_config)

2. **Smart Rate Limiting**: Applied after cache check, not on cache hits

3. **Automatic Streaming**: Detected based on callbacks or explicit flag

4. **Token Bucket**: Rate limiter uses token bucket with configurable burst

5. **Composable**: All optimizations work together seamlessly
