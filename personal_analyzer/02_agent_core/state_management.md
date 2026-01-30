# State Management trong Agent System

## TL;DR

Agent state được quản lý qua `intermediate_steps: list[tuple[AgentAction, str]]` - lưu trữ mọi action và observation. State được passed vào agent mỗi iteration qua `plan()` method, được format thành scratchpad string. `AgentExecutorIterator` quản lý state cho streaming. State có thể trim để giới hạn context size.

---

## State Components

```mermaid
graph TB
    subgraph "Agent State"
        IS[intermediate_steps<br/>list of (action, observation)]
        IT[iterations: int]
        TE[time_elapsed: float]
        IN[inputs: dict]
    end

    subgraph "Derived State"
        SP[agent_scratchpad: str]
        MSG[messages: list[BaseMessage]]
    end

    subgraph "Tracking"
        CB[callbacks]
        RM[run_manager]
    end

    IS --> SP
    IS --> MSG
    IT --> CHECK[should_continue]
    TE --> CHECK
```

---

## Core State Structure

### intermediate_steps

```python
# libs/langchain/langchain_classic/agents/agent.py:1573-1574

intermediate_steps: list[tuple[AgentAction, str]] = []
# Format: [(AgentAction, observation_string), ...]
```

**Example:**

```python
intermediate_steps = [
    (
        AgentAction(
            tool="search",
            tool_input="LangChain framework",
            log="Thought: I need to search\nAction: search\nAction Input: LangChain"
        ),
        "LangChain is a framework for building LLM applications..."
    ),
    (
        AgentAction(
            tool="calculator",
            tool_input="2 + 2",
            log="Thought: Now calculate\nAction: calculator\nAction Input: 2 + 2"
        ),
        "4"
    ),
]
```

### AgentStep as State Unit

```python
# libs/core/langchain_core/agents.py:131-144

@dataclass
class AgentStep(Serializable):
    """Single step in agent execution."""

    action: AgentAction
    """The action that was executed."""

    observation: Any
    """Result from tool execution."""

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert to message format."""
        return _convert_agent_observation_to_messages(
            self.action,
            self.observation
        )
```

---

## State Flow During Execution

```mermaid
sequenceDiagram
    participant Init as Initialization
    participant Loop as Main Loop
    participant Plan as Agent.plan()
    participant Tool as Tool Execution
    participant State as State Update

    Init->>Loop: intermediate_steps = []
    Init->>Loop: iterations = 0

    loop Each Iteration
        Loop->>Plan: plan(intermediate_steps)
        Plan->>Plan: Build scratchpad from state
        Plan-->>Loop: AgentAction | AgentFinish

        alt AgentAction
            Loop->>Tool: Execute tool
            Tool-->>Loop: observation
            Loop->>State: intermediate_steps.append((action, obs))
            State->>Loop: iterations += 1
        else AgentFinish
            Loop-->>Init: Return final result
        end
    end
```

---

## Scratchpad: State to Context Conversion

### String Format (Traditional Agents)

```python
# libs/langchain/langchain_classic/agents/agent.py:742-751

def _construct_scratchpad(
    self,
    intermediate_steps: list[tuple[AgentAction, str]],
) -> str:
    """Convert state to context string for LLM."""
    thoughts = ""
    for action, observation in intermediate_steps:
        thoughts += action.log          # Original LLM thought
        thoughts += f"\n{self.observation_prefix}{observation}\n{self.llm_prefix}"
    return thoughts

# Result example:
# """
# Thought: I should search for information
# Action: search
# Action Input: LangChain
# Observation: LangChain is a framework...
# Thought: Now I understand
# Action: ...
# """
```

### Message Format (Chat Agents)

```python
# libs/langchain/langchain_classic/agents/format_scratchpad/log_to_messages.py

def format_log_to_messages(
    intermediate_steps: list[tuple[AgentAction, str]],
    template_tool_response: str = "{observation}",
) -> list[BaseMessage]:
    """Convert state to chat messages."""
    messages = []
    for action, observation in intermediate_steps:
        # Add AI message with action
        messages.extend(action.messages)

        # Add tool result as human/tool message
        messages.append(
            HumanMessage(
                content=template_tool_response.format(observation=observation),
            )
        )
    return messages
```

### OpenAI Function Format

```python
# libs/langchain/langchain_classic/agents/format_scratchpad/openai_functions.py

def format_to_openai_function_messages(
    intermediate_steps: list[tuple[AgentAction, str]],
) -> list[BaseMessage]:
    """Convert to OpenAI function call format."""
    messages = []
    for action, observation in intermediate_steps:
        if isinstance(action, AgentActionMessageLog):
            # Use original message log
            messages.extend(action.message_log)
        else:
            # Create function call message
            messages.append(
                AIMessage(
                    content="",
                    additional_kwargs={
                        "function_call": {
                            "name": action.tool,
                            "arguments": json.dumps(action.tool_input),
                        }
                    },
                )
            )
        # Add function result
        messages.append(
            FunctionMessage(
                name=action.tool,
                content=str(observation),
            )
        )
    return messages
```

---

## AgentExecutorIterator: Stateful Iteration

```python
# libs/langchain/langchain_classic/agents/agent_iterator.py:40-432

class AgentExecutorIterator:
    """Stateful iterator for agent execution."""

    def __init__(
        self,
        agent_executor: AgentExecutor,
        inputs: Any,
        callbacks: Callbacks = None,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str | None = None,
        run_id: UUID | None = None,
        include_run_info: bool = False,
        yield_actions: bool = False,
    ):
        self._agent_executor = agent_executor
        self.inputs = inputs
        self.callbacks = callbacks
        self.tags = tags
        self.metadata = metadata
        self.run_name = run_name
        self.run_id = run_id
        self.include_run_info = include_run_info
        self.yield_actions = yield_actions

        # Initialize state
        self.reset()

    def reset(self) -> None:
        """Reset iterator to initial state."""
        self.intermediate_steps: list[tuple[AgentAction, str]] = []
        self.iterations = 0
        self.time_elapsed = 0.0
        self.start_time = time.time()

    def update_iterations(self) -> None:
        """Update iteration tracking."""
        self.iterations += 1
        self.time_elapsed = time.time() - self.start_time

    @property
    def name_to_tool_map(self) -> dict[str, BaseTool]:
        """Build tool lookup map."""
        return {tool.name: tool for tool in self._agent_executor.tools}
```

### Streaming with State

```python
# libs/langchain/langchain_classic/agents/agent_iterator.py:173-236

def __iter__(self) -> Iterator[AddableDict]:
    """Iterate over agent steps, maintaining state."""
    self.reset()

    # Setup callback manager
    callback_manager = CallbackManager.configure(
        self.callbacks,
        self._agent_executor.callbacks,
        verbose=self._agent_executor.verbose,
    )
    run_manager = callback_manager.on_chain_start(...)

    try:
        while self._agent_executor._should_continue(
            self.iterations,
            self.time_elapsed
        ):
            # Process next step
            next_step_seq: list[AgentAction | AgentStep] = []

            for chunk in self._agent_executor._iter_next_step(
                self.name_to_tool_map,
                self.inputs,
                self.intermediate_steps,
                run_manager=run_manager,
            ):
                next_step_seq.append(chunk)

                # Yield individual actions if requested
                if self.yield_actions:
                    if isinstance(chunk, AgentAction):
                        yield AddableDict(
                            actions=[chunk],
                            messages=chunk.messages
                        )
                    elif isinstance(chunk, AgentStep):
                        yield AddableDict(
                            steps=[chunk],
                            messages=chunk.messages
                        )

            # Consume and update state
            next_step = self._agent_executor._consume_next_step(next_step_seq)
            self.update_iterations()

            # Process output
            output = self._process_next_step_output(next_step, run_manager)
            is_final = "intermediate_step" not in output

            if not self.yield_actions or is_final:
                yield output
            if is_final:
                return

    except BaseException as e:
        run_manager.on_chain_error(e)
        raise

    # Max iterations reached
    yield self._stop(run_manager)
```

---

## State Trimming

Limit context size by trimming old steps:

```python
# libs/langchain/langchain_classic/agents/agent.py:1718-1729

def _prepare_intermediate_steps(
    self,
    intermediate_steps: list[tuple[AgentAction, str]],
) -> list[tuple[AgentAction, str]]:
    """Trim intermediate steps if needed."""

    # Keep only last N steps
    if (
        isinstance(self.trim_intermediate_steps, int)
        and self.trim_intermediate_steps > 0
    ):
        return intermediate_steps[-self.trim_intermediate_steps:]

    # Custom trimming function
    if callable(self.trim_intermediate_steps):
        return self.trim_intermediate_steps(intermediate_steps)

    # No trimming
    return intermediate_steps
```

**Configuration:**

```python
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    # Keep only last 5 steps
    trim_intermediate_steps=5,
    # Or custom function
    # trim_intermediate_steps=lambda steps: steps[-3:] if len(steps) > 3 else steps,
)
```

---

## State Persistence Patterns

### In-Memory (Default)

```python
# State lives only during execution
result = executor.invoke({"input": "question"})
# intermediate_steps cleared after execution
```

### With Memory Integration

```python
# libs/langchain/langchain_classic/chains/conversation.py

class ConversationChain(Chain):
    """Chain with memory for state persistence."""

    memory: BaseMemory = Field(default_factory=ConversationBufferMemory)

    def _call(self, inputs: dict, run_manager=None) -> dict:
        # Load memory into context
        external_context = self.memory.load_memory_variables(inputs)
        inputs = {**inputs, **external_context}

        # Run chain
        response = self.llm.predict(**inputs)

        # Save to memory
        self.memory.save_context(inputs, {"output": response})

        return {"output": response}
```

### Checkpointing (Custom)

```python
# Custom state persistence
class CheckpointingExecutor(AgentExecutor):
    checkpoint_handler: CheckpointHandler

    def _call(self, inputs, run_manager=None):
        # Load checkpoint if exists
        checkpoint = self.checkpoint_handler.load(inputs.get("session_id"))
        if checkpoint:
            intermediate_steps = checkpoint["intermediate_steps"]
        else:
            intermediate_steps = []

        # Run with state
        while self._should_continue(...):
            next_step = self._take_next_step(...)
            intermediate_steps.extend(next_step)

            # Save checkpoint
            self.checkpoint_handler.save(
                inputs.get("session_id"),
                {"intermediate_steps": intermediate_steps}
            )

        return self._return(...)
```

---

## State Access Patterns

### Return Intermediate Steps

```python
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    return_intermediate_steps=True,  # Include in output
)

result = executor.invoke({"input": "What is 2+2?"})

# Access state in result
print(result["output"])              # Final answer
print(result["intermediate_steps"])  # Full history
# [(AgentAction(...), "4"), ...]
```

### Streaming State Updates

```python
# Use iterator for real-time state access
for chunk in executor.iter({"input": "Complex question"}):
    if "actions" in chunk:
        print(f"Action: {chunk['actions'][0].tool}")
    if "steps" in chunk:
        print(f"Observation: {chunk['steps'][0].observation}")
    if "output" in chunk:
        print(f"Final: {chunk['output']}")
```

### Callback-Based State Tracking

```python
class StateTracker(BaseCallbackHandler):
    """Track state via callbacks."""

    def __init__(self):
        self.actions = []
        self.observations = []

    def on_agent_action(self, action: AgentAction, **kwargs):
        self.actions.append(action)

    def on_tool_end(self, output: str, **kwargs):
        self.observations.append(output)

tracker = StateTracker()
executor.invoke({"input": "..."}, config={"callbacks": [tracker]})

# Access tracked state
print(tracker.actions)
print(tracker.observations)
```

---

## State Diagram

```mermaid
stateDiagram-v2
    [*] --> Empty: Initialize

    Empty --> HasSteps: First action executed
    HasSteps --> HasSteps: More actions
    HasSteps --> Trimmed: trim_intermediate_steps
    Trimmed --> HasSteps: Continue execution

    HasSteps --> Final: AgentFinish
    Trimmed --> Final: AgentFinish
    HasSteps --> Stopped: Max iterations
    Trimmed --> Stopped: Max iterations

    Final --> [*]: return_intermediate_steps=True
    Final --> [*]: return output only
    Stopped --> [*]

    note right of HasSteps
        intermediate_steps grows
        with each (action, observation)
    end note

    note right of Trimmed
        Only keep last N steps
        to limit context size
    end note
```

---

## File References

| Component | File Path |
|-----------|-----------|
| intermediate_steps init | `libs/langchain/langchain_classic/agents/agent.py:1573-1574` |
| AgentStep class | `libs/core/langchain_core/agents.py:131-144` |
| Scratchpad construction | `libs/langchain/langchain_classic/agents/agent.py:742-751` |
| Message format | `libs/langchain/langchain_classic/agents/format_scratchpad/log_to_messages.py` |
| OpenAI format | `libs/langchain/langchain_classic/agents/format_scratchpad/openai_functions.py` |
| AgentExecutorIterator | `libs/langchain/langchain_classic/agents/agent_iterator.py` |
| State trimming | `libs/langchain/langchain_classic/agents/agent.py:1718-1729` |

---

## Key Takeaways

1. **Simple State Structure**: `intermediate_steps = [(AgentAction, observation), ...]` - list of tuples

2. **State → Context Conversion**: Scratchpad formatting converts state to LLM-readable context (string or messages)

3. **Immutable State Pattern**: New state derived from old, không modify in-place

4. **Context Size Management**: `trim_intermediate_steps` prevents unbounded growth

5. **Multiple Formats**: String scratchpad cho text models, messages cho chat models, function calls cho OpenAI

6. **Streaming Support**: `AgentExecutorIterator` maintains state across yielded chunks

7. **Flexible Access**: `return_intermediate_steps=True` hoặc callbacks cho state inspection

8. **Stateless by Default**: State không persist qua calls - cần custom implementation cho checkpointing
