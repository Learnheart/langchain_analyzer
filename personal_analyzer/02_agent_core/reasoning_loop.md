# Cơ Chế Reasoning Loop

## TL;DR

LangChain agent sử dụng **ReAct pattern** (Reasoning + Acting): LLM generates thought → decides action → tool executes → observation returned → cycle repeats. Loop được implement trong `AgentExecutor._call()` với iteration/time limits. Output parser dùng regex để extract action từ LLM text output.

---

## ReAct Pattern Overview

```mermaid
graph TB
    subgraph "ReAct Cycle"
        Q[Question/Input] --> T1[Thought]
        T1 --> A1[Action]
        A1 --> AI1[Action Input]
        AI1 --> O1[Observation]
        O1 --> T2[Thought]
        T2 --> A2[Action]
        A2 --> AI2[Action Input]
        AI2 --> O2[Observation]
        O2 --> T3[Final Thought]
        T3 --> FA[Final Answer]
    end

    style T1 fill:#e3f2fd
    style T2 fill:#e3f2fd
    style T3 fill:#e3f2fd
    style O1 fill:#fff3e0
    style O2 fill:#fff3e0
```

**Paper Reference:** "ReAct: Synergizing Reasoning and Acting in Language Models"

---

## The Reasoning Loop Implementation

### Main Loop trong AgentExecutor._call()

```python
# libs/langchain/langchain_classic/agents/agent.py:1570-1622

def _call(
    self,
    inputs: dict[str, str],
    run_manager: CallbackManagerForChainRun | None = None,
) -> dict[str, Any]:
    """Execute agent loop until completion."""

    # 1. Initialize state
    name_to_tool_map = {tool.name: tool for tool in self.tools}
    color_mapping = get_color_mapping([tool.name for tool in self.tools])
    intermediate_steps: list[tuple[AgentAction, str]] = []
    iterations = 0
    time_elapsed = 0.0
    start_time = time.time()

    # 2. Main reasoning loop
    while self._should_continue(iterations, time_elapsed):
        # 2a. Take next step (plan + execute)
        next_step_output = self._take_next_step(
            name_to_tool_map,
            color_mapping,
            inputs,
            intermediate_steps,
            run_manager=run_manager,
        )

        # 2b. Check if finished
        if isinstance(next_step_output, AgentFinish):
            return self._return(next_step_output, intermediate_steps)

        # 2c. Accumulate results
        intermediate_steps.extend(next_step_output)

        # 2d. Check for early tool return
        if len(next_step_output) == 1:
            tool_return = self._get_tool_return(next_step_output[0])
            if tool_return is not None:
                return self._return(tool_return, intermediate_steps)

        # 2e. Update counters
        iterations += 1
        time_elapsed = time.time() - start_time

    # 3. Handle max iterations exceeded
    output = self._action_agent.return_stopped_response(
        self.early_stopping_method,
        intermediate_steps,
        **inputs,
    )
    return self._return(output, intermediate_steps)
```

### Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant Executor as AgentExecutor
    participant Agent
    participant LLM
    participant Parser as OutputParser
    participant Tool

    User->>Executor: invoke({"input": "..."})
    Executor->>Executor: Initialize state

    loop While should_continue
        Executor->>Agent: plan(intermediate_steps, inputs)
        Agent->>Agent: Build scratchpad
        Agent->>LLM: Generate response
        LLM-->>Agent: Raw text output
        Agent->>Parser: parse(text)

        alt AgentFinish
            Parser-->>Agent: AgentFinish
            Agent-->>Executor: AgentFinish
            Executor-->>User: Final result
        else AgentAction
            Parser-->>Agent: AgentAction
            Agent-->>Executor: AgentAction
            Executor->>Tool: run(tool_input)
            Tool-->>Executor: observation
            Executor->>Executor: intermediate_steps.append()
        end
    end

    Note over Executor: Max iterations reached
    Executor-->>User: Stopped response
```

---

## Step-by-Step Breakdown

### Step 1: Plan (Agent Decision)

```python
# libs/langchain/langchain_classic/agents/agent.py:1317-1321

def _iter_next_step(
    self,
    name_to_tool_map: dict[str, BaseTool],
    color_mapping: dict[str, str],
    inputs: dict[str, str],
    intermediate_steps: list[tuple[AgentAction, str]],
    run_manager: CallbackManagerForChainRun | None = None,
) -> Iterator[AgentAction | AgentFinish | AgentStep]:
    """Iterate over next step, yielding actions and observations."""

    try:
        # Call agent's plan method
        output = self._action_agent.plan(
            intermediate_steps,
            callbacks=run_manager.get_child() if run_manager else None,
            **inputs,
        )
    except OutputParserException as e:
        # Handle parsing errors
        ...
```

### Step 2: Build Scratchpad (Context)

Agent tạo scratchpad từ intermediate_steps:

```python
# libs/langchain/langchain_classic/agents/agent.py:742-751

def _construct_scratchpad(
    self,
    intermediate_steps: list[tuple[AgentAction, str]],
) -> str:
    """Build context string from history."""
    thoughts = ""
    for action, observation in intermediate_steps:
        thoughts += action.log
        thoughts += f"\n{self.observation_prefix}{observation}\n{self.llm_prefix}"
    return thoughts
```

**Output Format:**

```
Thought: I should search for information about LangChain
Action: search
Action Input: LangChain framework
Observation: LangChain is a framework for developing applications...
Thought: Now I have information, let me analyze it
Action: analyze
Action Input: ...
Observation: ...
Thought:
```

### Step 3: LLM Generation

Agent gọi LLM với prompt đã có scratchpad:

```python
# libs/langchain/langchain_classic/agents/agent.py:460-490

def plan(
    self,
    intermediate_steps: list[tuple[AgentAction, str]],
    callbacks: Callbacks = None,
    **kwargs: Any,
) -> AgentAction | AgentFinish:
    """Given input, decide what to do."""

    # Build scratchpad
    scratchpad = self._construct_scratchpad(intermediate_steps)

    # Prepare inputs for LLM
    inputs = {
        **kwargs,
        "agent_scratchpad": scratchpad,
    }

    # Run LLM
    full_output = self.llm_chain.predict(
        callbacks=callbacks,
        **inputs,
    )

    # Parse output
    return self.output_parser.parse(full_output)
```

### Step 4: Output Parsing

Parser extract action từ LLM output:

```python
# libs/langchain/langchain_classic/agents/mrkl/output_parser.py:31-97

FINAL_ANSWER_ACTION = "Final Answer:"

class MRKLOutputParser(AgentOutputParser):
    """Parser for MRKL/ZeroShot agent output."""

    def parse(self, text: str) -> AgentAction | AgentFinish:
        """Parse LLM output to action or finish."""

        includes_answer = FINAL_ANSWER_ACTION in text

        # Regex to extract action and input
        regex = (
            r"Action\s*\d*\s*:[\s]*(.*?)[\s]*"
            r"Action\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)"
        )
        action_match = re.search(regex, text, re.DOTALL)

        # Handle conflict: both action and final answer
        if action_match and includes_answer:
            if text.find(FINAL_ANSWER_ACTION) < text.find(action_match.group(0)):
                # Final answer comes first
                return AgentFinish(
                    return_values={
                        "output": text.split(FINAL_ANSWER_ACTION)[-1].strip()
                    },
                    log=text,
                )
            raise OutputParserException(
                "Parsing LLM output produced both a final answer and an action"
            )

        # Extract action
        if action_match:
            action = action_match.group(1).strip()
            action_input = action_match.group(2).strip(" ").strip('"')
            return AgentAction(action, action_input, text)

        # Extract final answer
        if includes_answer:
            return AgentFinish(
                return_values={
                    "output": text.split(FINAL_ANSWER_ACTION)[-1].strip()
                },
                log=text,
            )

        # No valid output - raise with hint
        raise OutputParserException(
            f"Could not parse LLM output: `{text}`",
            observation="Invalid Format: Missing 'Action:' and 'Action Input:'",
            llm_output=text,
            send_to_llm=True,  # Hint: send error back to LLM for retry
        )
```

### Step 5: Tool Execution

```python
# libs/langchain/langchain_classic/agents/agent.py:1380-1417

def _perform_agent_action(
    self,
    name_to_tool_map: dict[str, BaseTool],
    color_mapping: dict[str, str],
    agent_action: AgentAction,
    run_manager: CallbackManagerForChainRun | None = None,
) -> AgentStep:
    """Execute a single agent action."""

    # Callback: action started
    if run_manager:
        run_manager.on_agent_action(agent_action, color="green")

    # Execute tool
    if agent_action.tool in name_to_tool_map:
        tool = name_to_tool_map[agent_action.tool]
        observation = tool.run(
            agent_action.tool_input,
            verbose=self.verbose,
            color=color_mapping.get(agent_action.tool),
            callbacks=run_manager.get_child() if run_manager else None,
        )
    else:
        # Invalid tool
        observation = InvalidTool().run({
            "requested_tool_name": agent_action.tool,
            "available_tool_names": list(name_to_tool_map.keys()),
        })

    return AgentStep(action=agent_action, observation=observation)
```

### Step 6: Update State

```python
# libs/langchain/langchain_classic/agents/agent.py:1594-1596

# After tool execution, append to intermediate_steps
intermediate_steps.extend(next_step_output)
# next_step_output = [(AgentAction, observation), ...]
```

---

## ReAct Prompt Template

```python
# libs/langchain/langchain_classic/agents/mrkl/prompt.py

PREFIX = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
```

---

## Error Handling in Loop

### Parse Error Recovery

```python
# libs/langchain/langchain_classic/agents/agent.py:1313-1361

def _iter_next_step(...):
    try:
        output = self._action_agent.plan(...)
    except OutputParserException as e:
        # Determine how to handle
        if isinstance(self.handle_parsing_errors, bool):
            raise_error = not self.handle_parsing_errors

        if raise_error:
            raise ValueError(
                "An output parsing error occurred. "
                "In order to pass this error back to the agent and have it try "
                "again, pass `handle_parsing_errors=True` to the AgentExecutor."
            )

        # Convert error to observation
        if isinstance(self.handle_parsing_errors, bool) and e.send_to_llm:
            observation = str(e.observation)
            text = e.llm_output
        elif isinstance(self.handle_parsing_errors, str):
            observation = self.handle_parsing_errors
        elif callable(self.handle_parsing_errors):
            observation = self.handle_parsing_errors(e)

        # Create error action
        output = AgentAction("_Exception", observation, text)
        yield AgentStep(
            action=output,
            observation=ExceptionTool().run(observation),
        )
        return
```

### Termination Conditions

```python
# libs/langchain/langchain_classic/agents/agent.py:1235-1238

def _should_continue(self, iterations: int, time_elapsed: float) -> bool:
    """Check if loop should continue."""
    if self.max_iterations is not None and iterations >= self.max_iterations:
        return False
    if self.max_execution_time is not None and time_elapsed >= self.max_execution_time:
        return False
    return True
```

---

## Chain-of-Thought Mechanism

### Implicit CoT trong ReAct

ReAct prompt forces "Thought:" prefix, triggering chain-of-thought:

```
Question: What is the capital of France and its population?

Thought: I need to find two pieces of information - the capital and its population.
         Let me start by searching for France's capital.
Action: search
Action Input: capital of France
Observation: Paris is the capital of France.

Thought: Now I know the capital is Paris. Let me find its population.
Action: search
Action Input: population of Paris
Observation: Paris has a population of approximately 2.1 million.

Thought: I now have both pieces of information.
Final Answer: The capital of France is Paris, with a population of about 2.1 million.
```

### Explicit CoT với Prompt Engineering

```python
# Custom prompt with explicit reasoning steps
COT_PREFIX = """You are a helpful assistant that thinks step by step.

For each question:
1. Break down the problem into sub-problems
2. Identify what information you need
3. Use tools to gather information
4. Synthesize the answer

Available tools:
{tools}

Question: {input}

Let me think step by step...
{agent_scratchpad}"""
```

---

## Async Reasoning Loop

```python
# libs/langchain/langchain_classic/agents/agent.py:1624-1695

async def _acall(
    self,
    inputs: dict[str, str],
    run_manager: AsyncCallbackManagerForChainRun | None = None,
) -> dict[str, str]:
    """Async version of the reasoning loop."""

    name_to_tool_map = {tool.name: tool for tool in self.tools}
    intermediate_steps: list[tuple[AgentAction, str]] = []
    iterations = 0
    time_elapsed = 0.0
    start_time = time.time()

    while self._should_continue(iterations, time_elapsed):
        # Async planning
        next_step_output = await self._atake_next_step(
            name_to_tool_map,
            inputs,
            intermediate_steps,
            run_manager=run_manager,
        )

        if isinstance(next_step_output, AgentFinish):
            return self._return(next_step_output, intermediate_steps)

        intermediate_steps.extend(next_step_output)
        iterations += 1
        time_elapsed = time.time() - start_time

    # Max iterations
    output = self._action_agent.return_stopped_response(
        self.early_stopping_method,
        intermediate_steps,
        **inputs,
    )
    return self._return(output, intermediate_steps)
```

### Parallel Tool Execution

```python
# libs/langchain/langchain_classic/agents/agent.py:1511

# For MultiActionAgent, execute tools in parallel
if isinstance(output, list):
    results = await asyncio.gather(*[
        self._aperform_agent_action(
            name_to_tool_map,
            action,
            run_manager,
        )
        for action in output
    ])
```

---

## Reasoning Loop Variants

### Standard Loop (ReAct)

```
Thought → Action → Observation → Thought → ... → Final Answer
```

### Plan-and-Execute

```
Plan (all steps) → Execute Step 1 → Execute Step 2 → ... → Synthesize
```

### Tree-of-Thoughts (không trong langchain-classic nhưng có thể implement)

```
                    Thought A
                   /    |    \
             Eval A1  Eval A2  Eval A3
                 \      |      /
                  Best Branch
                       |
                    Continue
```

---

## File References

| Component | File Path |
|-----------|-----------|
| Main reasoning loop | `libs/langchain/langchain_classic/agents/agent.py:1570-1622` |
| Async loop | `libs/langchain/langchain_classic/agents/agent.py:1624-1695` |
| Plan method | `libs/langchain/langchain_classic/agents/agent.py:460-490` |
| Scratchpad construction | `libs/langchain/langchain_classic/agents/agent.py:742-751` |
| MRKL output parser | `libs/langchain/langchain_classic/agents/mrkl/output_parser.py` |
| ReAct prompt | `libs/langchain/langchain_classic/agents/mrkl/prompt.py` |
| Tool execution | `libs/langchain/langchain_classic/agents/agent.py:1380-1417` |
| Error handling | `libs/langchain/langchain_classic/agents/agent.py:1313-1361` |

---

## Key Takeaways

1. **ReAct Pattern Core**: Thought → Action → Observation cycle forced by prompt structure

2. **Scratchpad as Memory**: Previous steps accumulated in `agent_scratchpad` variable, passed to LLM each iteration

3. **Regex-Based Parsing**: Output parsers use regex to extract `Action:` and `Action Input:` from LLM text

4. **Error Recovery**: `handle_parsing_errors=True` converts parse errors to observations, letting LLM retry

5. **Termination Safety**: Both `max_iterations` và `max_execution_time` prevent infinite loops

6. **Async Support**: Full async implementation với parallel tool execution for MultiActionAgent

7. **CoT Implicit**: ReAct's "Thought:" prefix naturally triggers chain-of-thought reasoning

8. **Modular Design**: Parser, agent, executor separated - dễ dàng swap components
