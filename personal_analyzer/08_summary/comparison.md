# So Sánh với Các Framework Khác

## TL;DR

LangChain là framework comprehensive nhất, nhưng cũng complex nhất. **LlamaIndex** focus RAG, **Haystack** focus pipelines, **Semantic Kernel** từ Microsoft. Mỗi framework có use case riêng.

---

## Framework Comparison

| Feature | LangChain | LlamaIndex | Haystack | Semantic Kernel |
|---------|-----------|------------|----------|-----------------|
| **Primary Focus** | General LLM apps | RAG/Search | NLP Pipelines | Enterprise AI |
| **Provider Support** | 50+ | 20+ | 15+ | OpenAI + Azure |
| **Complexity** | High | Medium | Medium | Medium |
| **Learning Curve** | Steep | Moderate | Moderate | Easy |
| **Python** | ✓ | ✓ | ✓ | ✓ |
| **JavaScript** | ✓ (langchain.js) | ✓ | ❌ | ✓ |
| **Agents** | ✓ Full | ✓ Basic | ✓ Basic | ✓ |
| **RAG** | ✓ | ✓ Best-in-class | ✓ | ✓ |
| **Memory** | ✓ Multiple types | ✓ | ✓ | ✓ |
| **Enterprise** | ✓ LangSmith | ❌ | ❌ | ✓ Azure |

---

## LangChain Strengths

1. **Most Comprehensive**: 50+ providers, many patterns
2. **Active Community**: Largest ecosystem
3. **LCEL**: Powerful composition model
4. **langgraph**: Advanced agent orchestration
5. **LangSmith**: Enterprise observability

## LangChain Weaknesses

1. **Complexity**: Steep learning curve
2. **Deprecation Debt**: Many deprecated APIs
3. **Over-abstraction**: Sometimes too many layers

---

## When to Use What

### Use LangChain when:
- Building complex agents với tools
- Need multiple LLM providers
- Want composable chains (LCEL)
- Enterprise features needed (LangSmith)

### Use LlamaIndex when:
- Primary focus is RAG
- Need advanced indexing/retrieval
- Simpler use case

### Use Haystack when:
- Production NLP pipelines
- Document processing focus
- Prefer component-based approach

### Use Semantic Kernel when:
- Microsoft/Azure ecosystem
- Enterprise integration
- Need C#/.NET support

---

## Code Comparison

### Simple Chat

**LangChain:**
```python
from langchain_openai import ChatOpenAI
model = ChatOpenAI()
response = model.invoke("Hello")
```

**LlamaIndex:**
```python
from llama_index.llms.openai import OpenAI
llm = OpenAI()
response = llm.complete("Hello")
```

### RAG

**LangChain:**
```python
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | parser
)
```

**LlamaIndex:**
```python
index = VectorStoreIndex.from_documents(docs)
query_engine = index.as_query_engine()
response = query_engine.query("Question")
```

---

## Key Takeaways

1. **LangChain**: Most comprehensive, best for complex agents
2. **LlamaIndex**: Best for RAG-focused applications
3. **Choose based on use case**: Don't over-engineer
4. **Can combine**: Use LlamaIndex retrieval với LangChain agents
