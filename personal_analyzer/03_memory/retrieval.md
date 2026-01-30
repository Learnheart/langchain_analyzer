# Cơ Chế Retrieve Memory

## TL;DR

Memory retrieval trong LangChain qua method `load_memory_variables(inputs)` - trả về dict được merge với chain inputs. Retrieval strategies khác nhau: Buffer types trả về full/windowed history, Summary types trả về compressed summary, Entity types dùng LLM extract entities rồi lookup, Vector types dùng semantic similarity search.

---

## Retrieval Flow trong Chain

```mermaid
sequenceDiagram
    participant User
    participant Chain
    participant Memory
    participant LLM

    User->>Chain: invoke({"input": "Question"})
    Chain->>Chain: prep_inputs()
    Chain->>Memory: load_memory_variables(inputs)
    Memory-->>Chain: {"history": "..."}
    Chain->>Chain: Merge inputs + memory vars
    Chain->>LLM: Execute with full context
    LLM-->>Chain: Response
    Chain->>Memory: save_context(inputs, outputs)
    Chain-->>User: Final result
```

---

## load_memory_variables() Interface

```python
# libs/langchain/langchain_classic/base_memory.py

class BaseMemory(ABC):
    @abstractmethod
    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Return memory variables for chain context.

        Args:
            inputs: Current chain inputs (may be used for retrieval query)

        Returns:
            Dict of memory_key -> content mappings to merge with inputs
        """
```

**Usage trong Chain:**

```python
# libs/langchain/langchain_classic/chains/base.py:471-487

def prep_inputs(self, inputs: dict[str, Any] | Any) -> dict[str, str]:
    """Prepare chain inputs, including adding inputs from memory."""
    if self.memory is not None:
        external_context = self.memory.load_memory_variables(inputs)
        inputs = dict(inputs, **external_context)
    return inputs
```

---

## Retrieval Strategies Comparison

| Memory Type | Query Used | Retrieval Method | Output Keys |
|------------|-----------|------------------|-------------|
| Buffer | None | Direct list/string | `history` |
| Window | None | Slice last k pairs | `history` |
| TokenBuffer | None | Pre-pruned buffer | `history` |
| Summary | None | Summary string | `history` |
| SummaryBuffer | None | Summary + recent | `history` |
| Entity | Current input | LLM extraction + lookup | `history`, `entities` |
| VectorStore | Current input | Semantic search | `history` |

---

## Async Retrieval

```python
# libs/langchain/langchain_classic/base_memory.py

class BaseMemory(ABC):
    async def aload_memory_variables(
        self,
        inputs: dict[str, Any]
    ) -> dict[str, Any]:
        """Async version with run_in_executor fallback."""
        return await run_in_executor(
            None,
            self.load_memory_variables,
            inputs
        )
```

**Override for true async:**

```python
class AsyncVectorStoreMemory(BaseMemory):
    async def aload_memory_variables(
        self,
        inputs: dict[str, Any]
    ) -> dict[str, Any]:
        query = inputs[self.input_key]
        # True async retrieval
        docs = await self.retriever.ainvoke(query)
        return {self.memory_key: docs}
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseMemory.load_memory_variables | `libs/langchain/langchain_classic/base_memory.py` |
| Chain.prep_inputs | `libs/langchain/langchain_classic/chains/base.py` |
| Buffer retrieval | `libs/langchain/langchain_classic/memory/buffer.py` |
| Window retrieval | `libs/langchain/langchain_classic/memory/buffer_window.py` |
| Summary retrieval | `libs/langchain/langchain_classic/memory/summary.py` |
| Entity retrieval | `libs/langchain/langchain_classic/memory/entity.py` |
| Vector retrieval | `libs/langchain/langchain_classic/memory/vectorstore.py` |

---

## Key Takeaways

1. **Single Interface**: All memory types return dict from `load_memory_variables()`

2. **Input-Dependent Retrieval**: Entity và Vector memory use current input as query

3. **Input-Independent Retrieval**: Buffer types just return stored state

4. **Multiple Return Keys**: Entity memory returns both `history` và `entities`

5. **Async Support**: Base class provides `aload_memory_variables()` with executor fallback

6. **Chain Integration**: `prep_inputs()` automatically merges memory output với user input
