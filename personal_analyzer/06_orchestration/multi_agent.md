# Multi-Agent Orchestration

## TL;DR

LangChain classic không có built-in multi-agent. Modern approach dùng **langgraph** cho agent graphs. Patterns: Supervisor (one controls others), Hierarchy (nested supervisors), Collaborative (peer agents).

---

## Multi-Agent Patterns

```mermaid
graph TB
    subgraph "Supervisor Pattern"
        SUP[Supervisor Agent]
        A1[Worker Agent 1]
        A2[Worker Agent 2]
        A3[Worker Agent 3]
        SUP --> A1
        SUP --> A2
        SUP --> A3
    end

    subgraph "Hierarchical Pattern"
        TOP[Top Supervisor]
        MID1[Mid Supervisor 1]
        MID2[Mid Supervisor 2]
        W1[Worker]
        W2[Worker]
        W3[Worker]
        TOP --> MID1
        TOP --> MID2
        MID1 --> W1
        MID1 --> W2
        MID2 --> W3
    end

    subgraph "Collaborative Pattern"
        CA1[Agent 1] <--> CA2[Agent 2]
        CA2 <--> CA3[Agent 3]
        CA3 <--> CA1
    end
```

---

## LangGraph Integration

```python
# Modern multi-agent với langgraph (external package)
from langgraph.graph import StateGraph, END

# Define state
class AgentState(TypedDict):
    messages: list[BaseMessage]
    next: str

# Create graph
graph = StateGraph(AgentState)

# Add agent nodes
graph.add_node("researcher", researcher_agent)
graph.add_node("writer", writer_agent)
graph.add_node("supervisor", supervisor_agent)

# Add edges
graph.add_edge("supervisor", "researcher")
graph.add_edge("supervisor", "writer")
graph.add_edge("researcher", "supervisor")
graph.add_edge("writer", "supervisor")

# Compile
app = graph.compile()
```

---

## Simple Multi-Agent (Classic)

```python
from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI

# Create specialized agents
researcher = AgentExecutor(
    agent=create_openai_tools_agent(llm, research_tools, research_prompt),
    tools=research_tools,
)

writer = AgentExecutor(
    agent=create_openai_tools_agent(llm, writing_tools, writing_prompt),
    tools=writing_tools,
)

# Supervisor coordinates
def supervisor(input_text: str) -> str:
    # Research first
    research = researcher.invoke({"input": f"Research: {input_text}"})

    # Then write
    article = writer.invoke({
        "input": f"Write article about: {input_text}",
        "research": research["output"],
    })

    return article["output"]
```

---

## File References

| Component | File Path |
|-----------|-----------|
| AgentExecutor | `libs/langchain/langchain_classic/agents/agent.py` |
| langgraph | External package: `langgraph` |

---

## Key Takeaways

1. **langgraph**: Modern solution cho complex multi-agent
2. **Patterns**: Supervisor, Hierarchy, Collaborative
3. **Classic**: Manual coordination between AgentExecutors
