# Vòng Đời Agent: Init → Run → Terminate

## TL;DR

Agent lifecycle gồm 3 phases: **Initialization** (create agent + executor từ LLM và tools), **Execution** (reasoning loop với plan → execute → observe), và **Termination** (AgentFinish, max iterations, timeout, hoặc error). `AgentExecutor` orchestrates entire lifecycle với callback hooks tại mỗi stage.

---

## Lifecycle Overview

```mermaid
graph TB
    subgraph "1. Initialization"
        CREATE[Create Agent]
        TOOLS[Register Tools]
        EXEC[Create AgentExecutor]
    end

    subgraph "2. Execution"
        INVOKE[invoke/ainvoke]
        LOOP[Reasoning Loop]
        PLAN[Plan]
        EXECUTE[Execute Tool]
        UPDATE[Update State]
    end

    subgraph "3. Termination"
        FINISH[AgentFinish]
        MAX_ITER[Max Iterations]
        TIMEOUT[Timeout]
        ERROR[Error]
    end

    CREATE --> TOOLS
    TOOLS --> EXEC
    EXEC --> INVOKE

    INVOKE --> LOOP
    LOOP --> PLAN
    PLAN --> EXECUTE
    EXECUTE --> UPDATE
    UPDATE --> LOOP

    PLAN --> FINISH
    LOOP --> MAX_ITER
    LOOP --> TIMEOUT
    UPDATE --> ERROR

    FINISH --> RESULT[Return Result]
    MAX_ITER --> RESULT
    TIMEOUT --> RESULT
    ERROR --> RAISE[Raise Exception]
```

---

## Phase 1: Initialization

### 1.1 Create Agent from LLM and Tools

```python
# libs/langchain/langchain_classic/agents/agent.py:114-159

@classmethod
def from_llm_and_tools(
    cls,
    llm: BaseLanguageModel,
    tools: Sequence[BaseTool],
    callback_manager: BaseCallbackManager | None = None,
    output_parser: AgentOutputParser | None = None,
    prefix: str = PREFIX,
    suffix: str = SUFFIX,
    format_instructions: str = FORMAT_INSTRUCTIONS,
    input_variables: list[str] | None = None,
    **kwargs: Any,
) -> "Agent":
    """Factory method to create agent."""

    # Step 1: Validate tools
    cls._validate_tools(tools)

    # Step 2: Create prompt with tool descriptions
    prompt = cls.create_prompt(
        tools,
        prefix=prefix,
        suffix=suffix,
        format_instructions=format_instructions,
        input_variables=input_variables,
    )

    # Step 3: Create LLM chain
    llm_chain = LLMChain(
        llm=llm,
        prompt=prompt,
        callback_manager=callback_manager,
    )

    # Step 4: Setup output parser
    tool_names = [tool.name for tool in tools]
    _output_parser = output_parser or cls._get_default_output_parser()

    # Step 5: Return agent instance
    return cls(
        llm_chain=llm_chain,
        allowed_tools=tool_names,
        output_parser=_output_parser,
        **kwargs,
    )
```

### 1.2 Tool Validation

```python
# libs/langchain/langchain_classic/agents/agent.py:180-195

@classmethod
def _validate_tools(cls, tools: Sequence[BaseTool]) -> None:
    """Validate tools for this agent type."""
    allowed_tools = cls._get_allowed_tools()

    # Check if agent supports all tools
    for tool in tools:
        if allowed_tools is not None and tool.name not in allowed_tools:
            raise ValueError(
                f"{cls.__name__} does not support tool {tool.name}."
            )

    # Check for duplicate names
    tool_names = [tool.name for tool in tools]
    if len(tool_names) != len(set(tool_names)):
        raise ValueError("Tool names must be unique.")
```

### 1.3 Create AgentExecutor

```python
# libs/langchain/langchain_classic/agents/agent.py:1059-1082

@classmethod
def from_agent_and_tools(
    cls,
    agent: BaseSingleActionAgent | BaseMultiActionAgent | Runnable,
    tools: Sequence[BaseTool],
    callbacks: Callbacks = None,
    **kwargs: Any,
) -> "AgentExecutor":
    """Create executor from agent and tools."""
    return cls(
        agent=agent,
        tools=tools,
        callbacks=callbacks,
        **kwargs,
    )

# Or direct instantiation
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=15,
    max_execution_time=120.0,
    return_intermediate_steps=True,
    handle_parsing_errors=True,
    verbose=True,
)
```

### 1.4 Modern Agent Creation (Runnable)

```python
# libs/langchain/langchain_classic/agents/react/agent.py:16-147

def create_react_agent(
    llm: BaseLanguageModel,
    tools: Sequence[BaseTool],
    prompt: BasePromptTemplate,
    output_parser: AgentOutputParser | None = None,
    tools_renderer: ToolsRenderer = render_text_description,
    *,
    stop_sequence: bool | list[str] = True,
) -> Runnable:
    """Create ReAct agent as Runnable."""

    # Build stop sequence
    if stop_sequence is True:
        stop = ["\nObservation"]
    elif stop_sequence is False:
        stop = None
    else:
        stop = stop_sequence

    # Partial prompt with tools
    prompt = prompt.partial(
        tools=tools_renderer(list(tools)),
        tool_names=", ".join([t.name for t in tools]),
    )

    # Build Runnable pipeline
    agent = (
        RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_log_to_messages(
                x["intermediate_steps"],
            )
        )
        | prompt
        | llm.bind(stop=stop)
        | (output_parser or ReActOutputParser())
    )

    return agent
```

---

## Phase 2: Execution

### 2.1 Entry Point: invoke()

```python
# libs/langchain/langchain_classic/agents/agent.py:1553-1568

def invoke(
    self,
    input: dict[str, Any] | str,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run agent from start to finish."""

    # Normalize input
    if isinstance(input, str):
        input = {self.input_keys[0]: input}

    # Configure callbacks
    config = ensure_config(config)
    callbacks = config.get("callbacks", [])

    # Execute main loop
    return self._call(input, run_manager=callbacks)
```

### 2.2 Main Execution Loop

```python
# libs/langchain/langchain_classic/agents/agent.py:1570-1622

def _call(
    self,
    inputs: dict[str, str],
    run_manager: CallbackManagerForChainRun | None = None,
) -> dict[str, Any]:
    """Execute the agent loop."""

    # === INITIALIZATION ===
    name_to_tool_map = {tool.name: tool for tool in self.tools}
    color_mapping = get_color_mapping([tool.name for tool in self.tools])
    intermediate_steps: list[tuple[AgentAction, str]] = []
    iterations = 0
    time_elapsed = 0.0
    start_time = time.time()

    # Callback: chain started
    if run_manager:
        run_manager.on_chain_start(...)

    # === MAIN LOOP ===
    while self._should_continue(iterations, time_elapsed):
        # Take next step
        next_step_output = self._take_next_step(
            name_to_tool_map,
            color_mapping,
            inputs,
            intermediate_steps,
            run_manager=run_manager,
        )

        # Check for completion
        if isinstance(next_step_output, AgentFinish):
            return self._return(next_step_output, intermediate_steps, run_manager)

        # Update state
        intermediate_steps.extend(next_step_output)

        # Check for early tool return
        if len(next_step_output) == 1:
            tool_return = self._get_tool_return(next_step_output[0])
            if tool_return is not None:
                return self._return(tool_return, intermediate_steps, run_manager)

        # Update counters
        iterations += 1
        time_elapsed = time.time() - start_time

    # === MAX ITERATIONS REACHED ===
    output = self._action_agent.return_stopped_response(
        self.early_stopping_method,
        intermediate_steps,
        **inputs,
    )
    return self._return(output, intermediate_steps, run_manager)
```

### 2.3 Single Step Execution

```python
# libs/langchain/langchain_classic/agents/agent.py:1420-1490

def _take_next_step(
    self,
    name_to_tool_map: dict[str, BaseTool],
    color_mapping: dict[str, str],
    inputs: dict[str, str],
    intermediate_steps: list[tuple[AgentAction, str]],
    run_manager: CallbackManagerForChainRun | None = None,
) -> AgentFinish | list[tuple[AgentAction, str]]:
    """Execute one step: plan and execute."""

    # Consume generator to get full output
    return self._consume_next_step(
        self._iter_next_step(
            name_to_tool_map,
            color_mapping,
            inputs,
            intermediate_steps,
            run_manager,
        )
    )

def _iter_next_step(
    self,
    name_to_tool_map: dict[str, BaseTool],
    color_mapping: dict[str, str],
    inputs: dict[str, str],
    intermediate_steps: list[tuple[AgentAction, str]],
    run_manager: CallbackManagerForChainRun | None = None,
) -> Iterator[AgentAction | AgentFinish | AgentStep]:
    """Iterate over next step, yielding intermediate results."""

    try:
        # === PLAN ===
        output = self._action_agent.plan(
            intermediate_steps,
            callbacks=run_manager.get_child() if run_manager else None,
            **inputs,
        )
    except OutputParserException as e:
        # Handle parsing error
        ...
        return

    # Check if finished
    if isinstance(output, AgentFinish):
        yield output
        return

    # === EXECUTE ===
    actions = output if isinstance(output, list) else [output]
    for action in actions:
        yield action  # Yield action before execution

        # Execute tool
        step = self._perform_agent_action(
            name_to_tool_map,
            color_mapping,
            action,
            run_manager,
        )
        yield step  # Yield step after execution
```

### 2.4 Tool Execution

```python
# libs/langchain/langchain_classic/agents/agent.py:1380-1417

def _perform_agent_action(
    self,
    name_to_tool_map: dict[str, BaseTool],
    color_mapping: dict[str, str],
    agent_action: AgentAction,
    run_manager: CallbackManagerForChainRun | None = None,
) -> AgentStep:
    """Execute a single tool."""

    # Callback: action started
    if run_manager:
        run_manager.on_agent_action(
            agent_action,
            color="green",
            verbose=self.verbose,
        )

    tool_run_kwargs = {}
    if run_manager:
        tool_run_kwargs["run_manager"] = run_manager.get_child()

    # Execute tool
    if agent_action.tool in name_to_tool_map:
        tool = name_to_tool_map[agent_action.tool]
        observation = tool.run(
            agent_action.tool_input,
            verbose=self.verbose,
            color=color_mapping.get(agent_action.tool),
            **tool_run_kwargs,
        )
    else:
        # Invalid tool
        observation = InvalidTool().run(
            {
                "requested_tool_name": agent_action.tool,
                "available_tool_names": list(name_to_tool_map.keys()),
            },
            **tool_run_kwargs,
        )

    return AgentStep(action=agent_action, observation=observation)
```

---

## Phase 3: Termination

### 3.1 Normal Completion (AgentFinish)

```python
# libs/langchain/langchain_classic/agents/agent.py:1240-1251

def _return(
    self,
    output: AgentFinish,
    intermediate_steps: list[tuple[AgentAction, str]],
    run_manager: CallbackManagerForChainRun | None = None,
) -> dict[str, Any]:
    """Finalize and return output."""

    # Callback: agent finished
    if run_manager:
        run_manager.on_agent_finish(
            output,
            color="green",
            verbose=self.verbose,
        )

    # Build output dict
    final_output = output.return_values

    # Include steps if requested
    if self.return_intermediate_steps:
        final_output["intermediate_steps"] = intermediate_steps

    return final_output
```

### 3.2 Max Iterations Exceeded

```python
# libs/langchain/langchain_classic/agents/agent.py:1617-1621

# When loop exits due to max_iterations
output = self._action_agent.return_stopped_response(
    self.early_stopping_method,
    intermediate_steps,
    **inputs,
)
return self._return(output, intermediate_steps, run_manager)
```

**Early Stopping Methods:**

```python
# libs/langchain/langchain_classic/agents/agent.py:110-136

def return_stopped_response(
    self,
    early_stopping_method: str,
    intermediate_steps: list[tuple[AgentAction, str]],
    **kwargs: Any,
) -> AgentFinish:
    """Handle max iteration exceeded."""

    if early_stopping_method == "force":
        # Simple message
        return AgentFinish(
            {"output": "Agent stopped due to iteration limit or time limit."},
            ""
        )

    elif early_stopping_method == "generate":
        # Let LLM generate final answer
        thoughts = self._construct_scratchpad(intermediate_steps)
        inputs = {
            **kwargs,
            "agent_scratchpad": thoughts,
        }
        # Add instruction to give final answer
        inputs["agent_scratchpad"] += (
            "\n\nI have been running for too many iterations. "
            "I must give my best final answer now.\n\n"
        )
        output = self.llm_chain.predict(**inputs)
        return self.output_parser.parse(output)

    raise ValueError(f"Unknown early_stopping_method: {early_stopping_method}")
```

### 3.3 Timeout

```python
# libs/langchain/langchain_classic/agents/agent.py:1235-1238

def _should_continue(self, iterations: int, time_elapsed: float) -> bool:
    """Check if execution should continue."""
    if self.max_iterations is not None and iterations >= self.max_iterations:
        return False
    if self.max_execution_time is not None and time_elapsed >= self.max_execution_time:
        return False
    return True
```

### 3.4 Error Termination

```python
# libs/langchain/langchain_classic/agents/agent.py:1313-1361

def _iter_next_step(...):
    try:
        output = self._action_agent.plan(...)
    except OutputParserException as e:
        # Option 1: Raise error
        if not self.handle_parsing_errors:
            raise ValueError(...)

        # Option 2: Convert to observation
        observation = str(e.observation)
        output = AgentAction("_Exception", observation, e.llm_output)
        yield AgentStep(
            action=output,
            observation=ExceptionTool().run(observation),
        )
        return
    except Exception as e:
        # Callback: error
        if run_manager:
            run_manager.on_chain_error(e)
        raise
```

---

## Lifecycle Callbacks

```python
# libs/core/langchain_core/callbacks/base.py

class BaseCallbackHandler:
    """Callback hooks for agent lifecycle."""

    # === INITIALIZATION ===
    def on_chain_start(
        self,
        serialized: dict,
        inputs: dict,
        **kwargs,
    ) -> None:
        """Called when chain/executor starts."""
        pass

    # === EXECUTION ===
    def on_agent_action(
        self,
        action: AgentAction,
        **kwargs,
    ) -> None:
        """Called when agent decides on action."""
        pass

    def on_tool_start(
        self,
        serialized: dict,
        input_str: str,
        **kwargs,
    ) -> None:
        """Called when tool execution starts."""
        pass

    def on_tool_end(
        self,
        output: str,
        **kwargs,
    ) -> None:
        """Called when tool execution ends."""
        pass

    # === TERMINATION ===
    def on_agent_finish(
        self,
        finish: AgentFinish,
        **kwargs,
    ) -> None:
        """Called when agent finishes successfully."""
        pass

    def on_chain_end(
        self,
        outputs: dict,
        **kwargs,
    ) -> None:
        """Called when chain/executor ends."""
        pass

    def on_chain_error(
        self,
        error: BaseException,
        **kwargs,
    ) -> None:
        """Called when chain/executor errors."""
        pass
```

---

## Complete Lifecycle Example

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import WikipediaQueryRun
from langchain_core.prompts import PromptTemplate

# === PHASE 1: INITIALIZATION ===

# 1.1 Create LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# 1.2 Create tools
tools = [
    WikipediaQueryRun(),
]

# 1.3 Create prompt
prompt = PromptTemplate.from_template("""
Answer the question using the following tools:

{tools}

Question: {input}
{agent_scratchpad}
""")

# 1.4 Create agent
agent = create_react_agent(llm, tools, prompt)

# 1.5 Create executor
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=10,
    max_execution_time=60.0,
    return_intermediate_steps=True,
    handle_parsing_errors=True,
    verbose=True,
)

# === PHASE 2: EXECUTION ===

# Custom callback for lifecycle tracking
class LifecycleTracker(BaseCallbackHandler):
    def on_chain_start(self, *args, **kwargs):
        print("🚀 Agent started")

    def on_agent_action(self, action, **kwargs):
        print(f"🔧 Action: {action.tool}")

    def on_tool_end(self, output, **kwargs):
        print(f"📋 Observation received")

    def on_agent_finish(self, finish, **kwargs):
        print("✅ Agent finished")

    def on_chain_error(self, error, **kwargs):
        print(f"❌ Error: {error}")

# Run with callback
result = executor.invoke(
    {"input": "What is the capital of France?"},
    config={"callbacks": [LifecycleTracker()]}
)

# === PHASE 3: TERMINATION ===

print(f"Output: {result['output']}")
print(f"Steps: {len(result['intermediate_steps'])}")
```

---

## Lifecycle State Diagram

```mermaid
stateDiagram-v2
    [*] --> Created: AgentExecutor()

    Created --> Running: invoke()
    Running --> Planning: Each iteration

    Planning --> Executing: AgentAction
    Planning --> Finished: AgentFinish

    Executing --> Planning: Update state
    Executing --> ErrorHandling: Tool error

    ErrorHandling --> Planning: handle_parsing_errors=True
    ErrorHandling --> Failed: Unhandled error

    Running --> Stopped: max_iterations
    Running --> Stopped: max_execution_time

    Finished --> [*]: Return result
    Stopped --> [*]: Return stopped response
    Failed --> [*]: Raise exception
```

---

## File References

| Component | File Path |
|-----------|-----------|
| from_llm_and_tools | `libs/langchain/langchain_classic/agents/agent.py:114-159` |
| AgentExecutor init | `libs/langchain/langchain_classic/agents/agent.py:1012-1082` |
| invoke() | `libs/langchain/langchain_classic/agents/agent.py:1553-1568` |
| _call() main loop | `libs/langchain/langchain_classic/agents/agent.py:1570-1622` |
| _take_next_step | `libs/langchain/langchain_classic/agents/agent.py:1420-1490` |
| _perform_agent_action | `libs/langchain/langchain_classic/agents/agent.py:1380-1417` |
| _return() | `libs/langchain/langchain_classic/agents/agent.py:1240-1251` |
| return_stopped_response | `libs/langchain/langchain_classic/agents/agent.py:110-136` |
| Callbacks | `libs/core/langchain_core/callbacks/base.py` |
| create_react_agent | `libs/langchain/langchain_classic/agents/react/agent.py` |

---

## Key Takeaways

1. **Three Phases**: Init (create components) → Execution (reasoning loop) → Termination (finish/stop/error)

2. **Factory Pattern**: `from_llm_and_tools()` simplifies initialization từ LLM và tools

3. **Loop Control**: `max_iterations` và `max_execution_time` prevent infinite execution

4. **Two Stopping Strategies**: "force" (simple message) vs "generate" (LLM generates final answer)

5. **Error Recovery**: `handle_parsing_errors=True` converts errors to observations for retry

6. **Callback Integration**: Hooks at every lifecycle stage cho observability

7. **Graceful Termination**: AgentFinish vs Stopped vs Error - khác nhau về output format

8. **Async Support**: `ainvoke()` và `_acall()` for async lifecycle
