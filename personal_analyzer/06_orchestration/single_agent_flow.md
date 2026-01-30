# Single Agent Flow

## TL;DR

Single agent flow qua `AgentExecutor`: nhận input → agent plans action → tool executes → observation returned → loop until finish. LCEL chains (`prompt | model | parser`) là simpler alternative cho non-agent flows.

---

## Agent Execution Flow

```mermaid
sequenceDiagram
    participant User
    participant Executor as AgentExecutor
    participant Agent
    participant LLM
    participant Tool

    User->>Executor: invoke({"input": "Question"})
    Executor->>Executor: Initialize state

    loop Until AgentFinish or max_iterations
        Executor->>Agent: plan(intermediate_steps)
        Agent->>Agent: Build scratchpad
        Agent->>LLM: Generate action
        LLM-->>Agent: Text output
        Agent->>Agent: Parse to AgentAction

        alt AgentFinish
            Agent-->>Executor: AgentFinish
            Executor-->>User: Final answer
        else AgentAction
            Agent-->>Executor: AgentAction(tool, input)
            Executor->>Tool: run(tool_input)
            Tool-->>Executor: Observation
            Executor->>Executor: Update intermediate_steps
        end
    end
```

---

## LCEL Chain Flow

```mermaid
graph LR
    INPUT[Input Dict] --> PROMPT[PromptTemplate]
    PROMPT --> MODEL[ChatModel]
    MODEL --> PARSER[OutputParser]
    PARSER --> OUTPUT[Structured Output]

    style INPUT fill:#e3f2fd
    style OUTPUT fill:#c8e6c9
```

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Simple chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{input}"),
])

chain = prompt | ChatOpenAI() | StrOutputParser()

result = chain.invoke({"input": "Hello"})
```

---

## Agent vs Chain Comparison

| Aspect | LCEL Chain | Agent |
|--------|-----------|-------|
| Complexity | Low | High |
| Tool Usage | No automatic | Yes |
| Iteration | Single pass | Multi-turn loop |
| Use Case | Direct Q&A | Complex reasoning |

---

## File References

| Component | File Path |
|-----------|-----------|
| AgentExecutor | `libs/langchain/langchain_classic/agents/agent.py` |
| Runnable pipe | `libs/core/langchain_core/runnables/base.py` |

---

## Key Takeaways

1. **AgentExecutor**: Manages reasoning loop với tools
2. **LCEL Chains**: Simpler, single-pass execution
3. **Composable**: Both use Runnable interface
