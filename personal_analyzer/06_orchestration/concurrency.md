# Xử Lý Parallel và Async

## TL;DR

LangChain hỗ trợ async native với `ainvoke()`, `abatch()`, `astream()`. Parallel execution qua `batch()` với `max_concurrency`. `RunnableParallel` cho concurrent branch execution. `asyncio.gather()` cho custom parallelism.

---

## Async Methods

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI()

# Sync
result = model.invoke("Hello")

# Async
result = await model.ainvoke("Hello")

# Async streaming
async for chunk in model.astream("Hello"):
    print(chunk.content)

# Async batch
results = await model.abatch(["Hello", "World", "Test"])
```

---

## Batch với Concurrency

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI()

# Process 100 inputs, 10 at a time
results = model.batch(
    ["Question " + str(i) for i in range(100)],
    config={"max_concurrency": 10},
)

# Async batch
results = await model.abatch(
    inputs,
    config={"max_concurrency": 10},
)
```

---

## RunnableParallel

```python
from langchain_core.runnables import RunnableParallel

# Execute branches concurrently
parallel = RunnableParallel(
    summary=summary_chain,
    keywords=keyword_chain,
    sentiment=sentiment_chain,
)

# All three run in parallel
result = await parallel.ainvoke({"text": "..."})
```

---

## Custom Parallelism

```python
import asyncio
from langchain_openai import ChatOpenAI

model = ChatOpenAI()

async def process_many(inputs: list[str]) -> list[str]:
    # Create tasks
    tasks = [model.ainvoke(inp) for inp in inputs]

    # Execute concurrently
    results = await asyncio.gather(*tasks)

    return [r.content for r in results]

# With semaphore for rate limiting
async def process_with_limit(inputs: list[str], limit: int = 5) -> list[str]:
    semaphore = asyncio.Semaphore(limit)

    async def limited_call(inp: str) -> str:
        async with semaphore:
            result = await model.ainvoke(inp)
            return result.content

    tasks = [limited_call(inp) for inp in inputs]
    return await asyncio.gather(*tasks)
```

---

## Agent Async

```python
from langchain_classic.agents import AgentExecutor

executor = AgentExecutor(agent=agent, tools=tools)

# Async agent execution
result = await executor.ainvoke({"input": "Question"})

# Async iteration
async for chunk in executor.aiter({"input": "Question"}):
    print(chunk)
```

---

## File References

| Component | File Path |
|-----------|-----------|
| Runnable async methods | `libs/core/langchain_core/runnables/base.py` |
| RunnableParallel | `libs/core/langchain_core/runnables/base.py` |
| AgentExecutor async | `libs/langchain/langchain_classic/agents/agent.py` |

---

## Key Takeaways

1. **Native Async**: All Runnables have async variants (`ainvoke`, `abatch`, `astream`)
2. **Batch Concurrency**: Control with `max_concurrency` in config
3. **RunnableParallel**: Built-in concurrent branch execution
4. **Custom Control**: Use `asyncio.gather()` và `Semaphore` for fine-grained control
