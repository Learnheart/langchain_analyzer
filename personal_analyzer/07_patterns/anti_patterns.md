# Anti-Patterns và Điểm Cải Thiện

## TL;DR

LangChain có một số điểm cần lưu ý: **Deprecation debt** (nhiều deprecated code), **Complexity in legacy** (langchain-classic quá lớn), **Memory system deprecated**, **Breaking changes risk** với public APIs.

---

## 1. Deprecation Debt

```python
# Nhiều code marked deprecated nhưng vẫn tồn tại
@deprecated(since="0.3.1", removal="1.0.0")
class ConversationBufferMemory(BaseChatMemory):
    ...

# Legacy imports maintained for compatibility
# Nhưng tạo confusion cho new users
```

**Impact**: New users có thể use deprecated APIs
**Mitigation**: Check deprecation warnings, use modern alternatives

---

## 2. Complexity in langchain-classic

```
langchain-classic/
├── agents/           # 10+ agent types
├── chains/           # 45+ chain types
├── memory/           # 10+ memory types
├── tools/            # 50+ tools
└── ...
```

**Issues**:
- Hard to maintain
- Overwhelming for new users
- Many similar implementations

**Better approach** (in new langchain):
- Minimal core
- Patterns in documentation
- Composable primitives (LCEL)

---

## 3. Memory System Design

```python
# Old pattern (deprecated)
class ConversationChain(Chain):
    memory: BaseMemory  # Coupled to chain

# New pattern (recommended)
from langchain_core.runnables.history import RunnableWithMessageHistory

chain = RunnableWithMessageHistory(
    model,
    get_session_history,  # External management
)
```

**Issue**: Memory tightly coupled to chains
**Solution**: External state management via `RunnableWithMessageHistory`

---

## 4. Breaking Changes Risk

```python
# Public API changes can break user code
class BaseTool(RunnableSerializable):
    # Adding required field = breaking change
    new_required_field: str  # ❌ Don't do this

    # Use optional with default instead
    new_field: str = "default"  # ✓ Safe
```

**Best practice**: Use keyword-only args for new parameters
```python
def method(self, existing_arg, *, new_arg: str = "default"):
    ...
```

---

## 5. Over-abstraction

```python
# Too many layers
User -> Chain -> Agent -> AgentExecutor -> Tool -> ...

# Sometimes simpler is better
User -> Model -> Parser -> Done
```

**Guideline**: Use simplest approach that works
- Simple Q&A: Just model + parser
- Need tools: Add agent
- Complex workflow: Use langgraph

---

## 6. Inconsistent Async Support

```python
# Some methods have true async
async def _agenerate(self, messages, **kwargs):
    # Real async implementation
    ...

# Others just wrap sync
async def _agenerate(self, messages, **kwargs):
    return await run_in_executor(None, self._generate, messages)
```

**Impact**: May not get full async benefits
**Check**: Whether provider actually supports async

---

## Recommendations

### For Library Users

1. **Prefer new APIs**: `langchain` v1 over `langchain-classic`
2. **Check deprecations**: Run with warnings enabled
3. **Use LCEL**: Simpler than legacy chains
4. **langgraph for complex flows**: Not legacy agents

### For Contributors

1. **Don't break public APIs**: Use optional params
2. **Deprecate before removal**: Give migration path
3. **Keep core minimal**: Move features to separate packages
4. **Document patterns**: Better than many implementations

---

## File References

| Topic | Location |
|-------|----------|
| Deprecation warnings | `libs/core/langchain_core/_api/deprecation.py` |
| Legacy memory | `libs/langchain/langchain_classic/memory/` |
| Modern history | `libs/core/langchain_core/runnables/history.py` |

---

## Key Takeaways

1. **Deprecation Debt**: Many deprecated but still-used APIs
2. **Complexity**: langchain-classic is large, prefer modern stack
3. **External State**: Memory should be externally managed
4. **API Stability**: Be careful with breaking changes
5. **Simplicity**: Use simplest solution that works
