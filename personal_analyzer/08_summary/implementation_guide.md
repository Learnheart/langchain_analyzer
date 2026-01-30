# Hướng Dẫn Áp Dụng vào Project

## TL;DR

Để apply LangChain patterns vào project: Start với LCEL chains, add tools khi cần, use langgraph cho complex flows. Keep it simple - don't over-engineer.

---

## Step-by-Step Implementation

### Step 1: Simple Chain

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Start simple
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{input}"),
])

chain = prompt | ChatOpenAI() | StrOutputParser()

# Use it
response = chain.invoke({"input": "Hello"})
```

### Step 2: Add Structured Output

```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

class Response(BaseModel):
    answer: str
    confidence: float

parser = PydanticOutputParser(pydantic_object=Response)

chain = prompt | model | parser
result: Response = chain.invoke({"input": "..."})
```

### Step 3: Add Tools (When Needed)

```python
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Search the web."""
    return external_search(query)

@tool
def calculator(expression: str) -> str:
    """Calculate math."""
    return str(eval(expression))

# Bind to model
model_with_tools = model.bind_tools([search, calculator])
```

### Step 4: Simple Agent

```python
from langchain.agents import create_react_agent, AgentExecutor

agent = create_react_agent(model, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)

result = executor.invoke({"input": "Search and calculate..."})
```

### Step 5: Complex Flow (langgraph)

```python
from langgraph.graph import StateGraph

graph = StateGraph(MyState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge("agent", "tools")
graph.add_conditional_edges("tools", should_continue)

app = graph.compile()
```

---

## Project Structure

```
my_project/
├── chains/
│   ├── __init__.py
│   ├── qa_chain.py         # Simple Q&A
│   └── rag_chain.py        # RAG chain
├── tools/
│   ├── __init__.py
│   ├── search.py           # Search tool
│   └── database.py         # DB tool
├── agents/
│   ├── __init__.py
│   └── research_agent.py   # Agent với tools
├── prompts/
│   ├── __init__.py
│   └── templates.py        # Prompt templates
└── main.py
```

---

## Best Practices

### 1. Start Simple

```python
# Don't start with agents
# Start with simple chain
chain = prompt | model | parser
```

### 2. Use Type Hints

```python
from langchain_core.runnables import Runnable

def process(chain: Runnable[dict, str], input: dict) -> str:
    return chain.invoke(input)
```

### 3. External State Management

```python
# Don't use legacy memory
# Use external store
store = {}

def get_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain = RunnableWithMessageHistory(model, get_history)
```

### 4. Error Handling

```python
from langchain_core.tools import tool, ToolException

@tool(handle_tool_error=True)
def risky_tool(input: str) -> str:
    try:
        return external_api(input)
    except Exception as e:
        raise ToolException(f"Failed: {e}")
```

### 5. Observability

```python
from langchain_core.callbacks import StdOutCallbackHandler

# Development
chain.invoke(input, config={"callbacks": [StdOutCallbackHandler()]})

# Production - use LangSmith
# Set LANGCHAIN_TRACING_V2=true
```

---

## Common Patterns

### RAG Pattern

```python
from langchain_core.runnables import RunnablePassthrough

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | parser
)
```

### Routing Pattern

```python
from langchain_core.runnables import RunnableBranch

router = RunnableBranch(
    (lambda x: "math" in x["input"], math_chain),
    (lambda x: "code" in x["input"], code_chain),
    default_chain,
)
```

### Parallel Pattern

```python
from langchain_core.runnables import RunnableParallel

parallel = RunnableParallel(
    summary=summary_chain,
    keywords=keyword_chain,
)
```

---

## Checklist

- [ ] Start with simple LCEL chain
- [ ] Add structured output khi cần
- [ ] Add tools chỉ khi thật sự cần
- [ ] Use external state management
- [ ] Add error handling
- [ ] Setup observability
- [ ] Consider langgraph cho complex flows

---

## Key Takeaways

1. **Start Simple**: LCEL chain trước, agent sau
2. **Incremental Complexity**: Add features khi cần
3. **External State**: Don't use legacy memory
4. **Type Safety**: Use Pydantic và type hints
5. **Observability**: LangSmith cho production
