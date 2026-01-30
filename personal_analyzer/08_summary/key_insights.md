# Key Insights từ LangChain Analysis

## TL;DR

LangChain là framework mature với architecture 3 lớp (Core → Implementation → Partners). Core concept là **Runnable** interface cho composability. Modern approach ưu tiên LCEL và langgraph over legacy chains/agents.

---

## Top 10 Insights

### 1. Runnable là Core Abstraction

```python
class Runnable(Generic[Input, Output], ABC):
    def invoke(self, input: Input) -> Output: ...
    async def ainvoke(self, input: Input) -> Output: ...
    def batch(self, inputs: list[Input]) -> list[Output]: ...
    def stream(self, input: Input) -> Iterator[Output]: ...
```

**Mọi thứ đều là Runnable**: Models, prompts, parsers, tools, chains - tất cả implement cùng interface.

### 2. LCEL Thay Thế Legacy Chains

```python
# Legacy (deprecated)
chain = LLMChain(llm=model, prompt=prompt)

# Modern (LCEL)
chain = prompt | model | parser
```

**LCEL đơn giản hơn và flexible hơn**.

### 3. Partner Isolation Pattern

```
langchain-core (no LLM SDKs)
     ↓
langchain-openai (only openai SDK)
langchain-anthropic (only anthropic SDK)
```

**Minimize dependencies**, avoid conflicts.

### 4. Lazy Loading for Performance

```python
def __getattr__(attr_name):
    module_name = _dynamic_imports.get(attr_name)
    return import_attr(attr_name, module_name)
```

**Import chỉ khi cần**, faster startup.

### 5. Async-First Design

```python
def invoke(self, input):
    return asyncio.run(self.ainvoke(input))

async def ainvoke(self, input):
    # Primary implementation
    ...
```

**Async là primary**, sync wraps async.

### 6. Memory Đang Deprecated

```python
# Old (deprecated)
ConversationBufferMemory()

# New
RunnableWithMessageHistory(model, get_session_history)
```

**External state management** là hướng đi mới.

### 7. Tool System Well-Designed

```python
@tool
def search(query: str) -> str:
    """Search the web."""
    return results
```

**Schema từ signature**, simple decorator API.

### 8. Callback System Extensible

```python
class MyCallback(BaseCallbackHandler):
    def on_llm_start(self, ...): ...
    def on_tool_end(self, ...): ...
```

**Observer pattern** cho tracing, monitoring, custom logic.

### 9. langgraph cho Complex Flows

```python
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_edge("agent", "tools")
app = graph.compile()
```

**Graph-based orchestration** thay thế AgentExecutor cho complex workflows.

### 10. Version Strategy Clear

| Package | Purpose |
|---------|---------|
| langchain-core | Stable abstractions |
| langchain | Modern thin wrapper |
| langchain-classic | Legacy, maintenance only |

---

## Architecture Principles

1. **Separation of Concerns**: Core ≠ Implementation ≠ Providers
2. **Composability**: Everything via `|` operator
3. **Extensibility**: Abstract base classes + callbacks
4. **Backward Compatibility**: Legacy code still works
5. **Minimal Dependencies**: Core has ~7 deps only

---

## File References

| Insight | Key Files |
|---------|-----------|
| Runnable interface | `libs/core/langchain_core/runnables/base.py` |
| LCEL composition | `libs/core/langchain_core/runnables/` |
| Partner pattern | `libs/partners/*/pyproject.toml` |
| Lazy imports | `libs/core/langchain_core/*/__init__.py` |
| Tool system | `libs/core/langchain_core/tools/` |
| Callbacks | `libs/core/langchain_core/callbacks/` |

---

## Key Takeaways

1. **Learn Runnable Interface First**: Foundation của mọi thứ
2. **Use LCEL**: Simpler và powerful hơn legacy chains
3. **Partner Packages**: Install chỉ những gì cần
4. **External State**: Manage memory/history externally
5. **langgraph for Agents**: Modern approach cho complex flows
