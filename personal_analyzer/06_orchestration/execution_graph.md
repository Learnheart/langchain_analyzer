# Chain/Graph Execution Pattern

## TL;DR

LangChain sử dụng **LCEL** (LangChain Expression Language) để compose Runnables với `|` operator. Complex flows dùng `RunnableBranch`, `RunnableParallel`, `RunnablePassthrough`. Graph execution qua `langgraph`.

---

## LCEL Operators

```mermaid
graph LR
    subgraph "Sequence (|)"
        A1[Runnable A] --> B1[Runnable B] --> C1[Runnable C]
    end

    subgraph "Parallel"
        INPUT[Input]
        INPUT --> PA[Runnable A]
        INPUT --> PB[Runnable B]
        PA --> MERGE[Merge]
        PB --> MERGE
    end

    subgraph "Branch"
        COND{Condition}
        COND -->|True| BT[Branch True]
        COND -->|False| BF[Branch False]
    end
```

---

## RunnableSequence (Pipe)

```python
from langchain_core.runnables import RunnableLambda

# Using | operator
chain = prompt | model | parser

# Equivalent to:
from langchain_core.runnables import RunnableSequence
chain = RunnableSequence(first=prompt, middle=[model], last=parser)

# Invoke
result = chain.invoke({"input": "Hello"})
```

---

## RunnableParallel

```python
from langchain_core.runnables import RunnableParallel

# Execute in parallel, merge results
parallel = RunnableParallel(
    summary=summary_chain,
    translation=translation_chain,
    sentiment=sentiment_chain,
)

result = parallel.invoke({"text": "Hello world"})
# {"summary": "...", "translation": "...", "sentiment": "..."}
```

---

## RunnableBranch

```python
from langchain_core.runnables import RunnableBranch

# Conditional routing
branch = RunnableBranch(
    (lambda x: "math" in x["input"].lower(), math_chain),
    (lambda x: "code" in x["input"].lower(), code_chain),
    default_chain,  # Fallback
)

result = branch.invoke({"input": "Calculate 2+2"})
# Routes to math_chain
```

---

## RunnablePassthrough

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# Pass input through while adding computed values
chain = RunnableParallel(
    context=retriever,
    question=RunnablePassthrough(),
) | prompt | model

# Input: "What is AI?"
# To prompt: {"context": [docs], "question": "What is AI?"}
```

---

## File References

| Component | File Path |
|-----------|-----------|
| RunnableSequence | `libs/core/langchain_core/runnables/base.py` |
| RunnableParallel | `libs/core/langchain_core/runnables/base.py` |
| RunnableBranch | `libs/core/langchain_core/runnables/branch.py` |
| RunnablePassthrough | `libs/core/langchain_core/runnables/passthrough.py` |

---

## Key Takeaways

1. **LCEL**: Compose với `|` operator
2. **Parallel**: Execute branches concurrently
3. **Branch**: Conditional routing based on input
4. **Passthrough**: Forward input while adding values
