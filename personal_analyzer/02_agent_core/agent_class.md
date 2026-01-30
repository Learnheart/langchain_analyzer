# Phân Tích Agent Classes

## TL;DR

LangChain có 2 lớp agent classes: **Core abstractions** (`AgentAction`, `AgentFinish`, `AgentStep`) trong `langchain-core`, và **Implementation classes** (`BaseSingleActionAgent`, `BaseMultiActionAgent`, `AgentExecutor`) trong `langchain-classic`. Agent quyết định action → Tool thực thi → Observation trả về → Loop tiếp tục cho đến khi `AgentFinish`.

---

## Agent Class Hierarchy

```mermaid
classDiagram
    class Serializable {
        <<abstract>>
        +to_dict()
        +from_dict()
    }

    class AgentAction {
        +tool: str
        +tool_input: str | dict
        +log: str
        +type: "AgentAction"
        +messages: Sequence[BaseMessage]
    }

    class AgentActionMessageLog {
        +message_log: Sequence[BaseMessage]
        +type: "AgentActionMessageLog"
    }

    class AgentFinish {
        +return_values: dict
        +log: str
        +type: "AgentFinish"
        +messages: Sequence[BaseMessage]
    }

    class AgentStep {
        +action: AgentAction
        +observation: Any
        +messages: Sequence[BaseMessage]
    }

    class BaseSingleActionAgent {
        <<abstract>>
        +input_keys: list[str]
        +return_values: list[str]
        +plan(intermediate_steps, **kwargs)
        +aplan(intermediate_steps, **kwargs)
        +return_stopped_response()
    }

    class BaseMultiActionAgent {
        <<abstract>>
        +plan() list[AgentAction] | AgentFinish
    }

    class Agent {
        +llm_chain: LLMChain
        +output_parser: AgentOutputParser
        +allowed_tools: list[str]
        +_construct_scratchpad()
    }

    class AgentExecutor {
        +agent: Agent | Runnable
        +tools: Sequence[BaseTool]
        +max_iterations: int
        +max_execution_time: float
        +invoke()
        +_call()
    }

    Serializable <|-- AgentAction
    Serializable <|-- AgentFinish
    Serializable <|-- AgentStep
    AgentAction <|-- AgentActionMessageLog

    BaseSingleActionAgent <|-- Agent
    BaseSingleActionAgent <|-- BaseMultiActionAgent

    Agent <|-- ZeroShotAgent
    Agent <|-- ReActAgent
    Agent <|-- ChatAgent
```

---

## Core Data Structures (langchain-core)

### AgentAction

Đại diện cho quyết định gọi tool của agent:

```python
# libs/core/langchain_core/agents.py:44-103

@dataclass
class AgentAction(Serializable):
    """Agent decision to execute a tool."""

    tool: str
    """Name of the tool to execute."""

    tool_input: str | dict[str, Any]
    """Input to pass to the tool."""

    log: str
    """Full LLM output that led to this action."""

    type: Literal["AgentAction"] = "AgentAction"

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert action to messages for chat history."""
        return _convert_agent_action_to_messages(self.tool, self.tool_input)

    def __init__(
        self,
        tool: str,
        tool_input: str | dict[str, Any],
        log: str,
        type: Literal["AgentAction"] = "AgentAction",
        **kwargs: Any,
    ):
        # Support positional args for backward compatibility
        super().__init__(tool=tool, tool_input=tool_input, log=log, type=type, **kwargs)
```

**Ví dụ:**

```python
action = AgentAction(
    tool="search",
    tool_input="LangChain framework",
    log="Thought: I should search for information\nAction: search\nAction Input: LangChain framework"
)
```

### AgentActionMessageLog

Extended version với message history:

```python
# libs/core/langchain_core/agents.py:105-128

@dataclass
class AgentActionMessageLog(AgentAction):
    """AgentAction with full message log."""

    message_log: Sequence[BaseMessage] = field(default_factory=list)
    """Full conversation history leading to this action."""

    type: Literal["AgentActionMessageLog"] = "AgentActionMessageLog"

    @property
    def messages(self) -> Sequence[BaseMessage]:
        return list(self.message_log)
```

### AgentStep

Kết quả của việc thực thi một action:

```python
# libs/core/langchain_core/agents.py:131-144

@dataclass
class AgentStep(Serializable):
    """Result of running an AgentAction."""

    action: AgentAction
    """The action that was taken."""

    observation: Any
    """Result from tool execution."""

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert step to messages."""
        return _convert_agent_observation_to_messages(
            self.action,
            self.observation
        )
```

### AgentFinish

Terminal state - agent đã hoàn thành:

```python
# libs/core/langchain_core/agents.py:146-189

@dataclass
class AgentFinish(Serializable):
    """Agent has completed and returned final output."""

    return_values: dict[str, Any]
    """Final output values."""

    log: str
    """Full LLM output leading to this finish."""

    type: Literal["AgentFinish"] = "AgentFinish"

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert finish to message format."""
        return [AIMessage(content=self.log)]
```

**Ví dụ:**

```python
finish = AgentFinish(
    return_values={"output": "LangChain is a framework for building LLM applications."},
    log="Thought: I now know the answer.\nFinal Answer: LangChain is a framework..."
)
```

---

## Implementation Classes (langchain-classic)

### BaseSingleActionAgent

Abstract base cho agents thực hiện 1 action per step:

```python
# libs/langchain/langchain_classic/agents/agent.py:55-219

class BaseSingleActionAgent(BaseModel):
    """Base class for single action agents."""

    @property
    def input_keys(self) -> list[str]:
        """Keys expected in input dict."""
        return ["input"]

    @property
    def return_values(self) -> list[str]:
        """Keys in return dict."""
        return ["output"]

    @abstractmethod
    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> AgentAction | AgentFinish:
        """
        Decide next action based on current state.

        Args:
            intermediate_steps: Previous (action, observation) pairs
            callbacks: Callback handlers
            **kwargs: Additional inputs (e.g., user query)

        Returns:
            AgentAction to execute or AgentFinish if done
        """

    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> AgentAction | AgentFinish:
        """Async version of plan."""
        return await run_in_executor(
            None,
            self.plan,
            intermediate_steps,
            callbacks=callbacks,
            **kwargs,
        )

    def return_stopped_response(
        self,
        early_stopping_method: str,
        intermediate_steps: list[tuple[AgentAction, str]],
        **kwargs: Any,
    ) -> AgentFinish:
        """
        Handle max iteration/time exceeded.

        Args:
            early_stopping_method: "force" or "generate"
            intermediate_steps: Current agent history
        """
        if early_stopping_method == "force":
            return AgentFinish(
                {"output": "Agent stopped due to iteration limit or time limit."},
                ""
            )
        elif early_stopping_method == "generate":
            # Let LLM generate final answer
            ...
```

### BaseMultiActionAgent

Cho agents có thể thực hiện nhiều actions song song:

```python
# libs/langchain/langchain_classic/agents/agent.py:221-358

class BaseMultiActionAgent(BaseModel):
    """Agent that can return multiple actions."""

    @abstractmethod
    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> list[AgentAction] | AgentFinish:
        """
        Returns:
            List of AgentActions to execute in parallel
            OR AgentFinish if done
        """
```

### Agent (Concrete Base)

Template method pattern cho agent implementation:

```python
# libs/langchain/langchain_classic/agents/agent.py:360-540

class Agent(BaseSingleActionAgent):
    """Agent that uses LLMChain for decision making."""

    llm_chain: LLMChain
    """LLM chain for generating responses."""

    output_parser: AgentOutputParser
    """Parser to extract action from LLM output."""

    allowed_tools: list[str]
    """Valid tool names."""

    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> AgentAction | AgentFinish:
        # 1. Build scratchpad from history
        scratchpad = self._construct_scratchpad(intermediate_steps)

        # 2. Prepare inputs
        inputs = {
            **kwargs,
            "agent_scratchpad": scratchpad,
        }

        # 3. Run LLM
        full_output = self.llm_chain.predict(
            callbacks=callbacks,
            **inputs,
        )

        # 4. Parse output to action
        return self.output_parser.parse(full_output)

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

    @classmethod
    def from_llm_and_tools(
        cls,
        llm: BaseLanguageModel,
        tools: Sequence[BaseTool],
        output_parser: AgentOutputParser | None = None,
        prefix: str = PREFIX,
        suffix: str = SUFFIX,
        **kwargs: Any,
    ) -> "Agent":
        """Factory method to create agent from LLM and tools."""
        # 1. Validate tools
        cls._validate_tools(tools)

        # 2. Create prompt with tool descriptions
        prompt = cls.create_prompt(
            tools,
            prefix=prefix,
            suffix=suffix,
        )

        # 3. Create LLM chain
        llm_chain = LLMChain(llm=llm, prompt=prompt)

        # 4. Return agent instance
        return cls(
            llm_chain=llm_chain,
            allowed_tools=[t.name for t in tools],
            output_parser=output_parser or cls._get_default_output_parser(),
            **kwargs,
        )
```

---

## AgentExecutor - The Orchestrator

Main class điều phối agent execution:

```python
# libs/langchain/langchain_classic/agents/agent.py:1012-1200

class AgentExecutor(Chain):
    """Execute agent loop until completion."""

    agent: BaseSingleActionAgent | BaseMultiActionAgent | Runnable
    """The agent to run."""

    tools: Sequence[BaseTool]
    """Available tools."""

    return_intermediate_steps: bool = False
    """Include step history in output."""

    max_iterations: int | None = 15
    """Max reasoning iterations."""

    max_execution_time: float | None = None
    """Max total execution time in seconds."""

    early_stopping_method: str = "force"
    """How to stop: "force" or "generate"."""

    handle_parsing_errors: bool | str | Callable = False
    """How to handle LLM output parsing errors."""

    trim_intermediate_steps: int | Callable = -1
    """Limit history passed to agent."""

    @property
    def input_keys(self) -> list[str]:
        return self.agent.input_keys

    @property
    def output_keys(self) -> list[str]:
        if self.return_intermediate_steps:
            return self.agent.return_values + ["intermediate_steps"]
        return self.agent.return_values
```

**Key Methods:**

```python
class AgentExecutor(Chain):
    def _should_continue(self, iterations: int, time_elapsed: float) -> bool:
        """Check if loop should continue."""
        if self.max_iterations is not None and iterations >= self.max_iterations:
            return False
        if self.max_execution_time is not None and time_elapsed >= self.max_execution_time:
            return False
        return True

    def _take_next_step(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        inputs: dict[str, str],
        intermediate_steps: list[tuple[AgentAction, str]],
        run_manager: CallbackManagerForChainRun | None = None,
    ) -> AgentFinish | list[tuple[AgentAction, str]]:
        """Execute one iteration of the agent loop."""
        # 1. Get agent decision
        output = self.agent.plan(
            intermediate_steps,
            callbacks=run_manager.get_child() if run_manager else None,
            **inputs,
        )

        # 2. If finished, return
        if isinstance(output, AgentFinish):
            return output

        # 3. Execute action(s)
        actions = output if isinstance(output, list) else [output]
        results = []
        for action in actions:
            observation = self._perform_agent_action(
                name_to_tool_map,
                color_mapping,
                action,
                run_manager,
            )
            results.append((action, observation))

        return results
```

---

## Concrete Agent Types

### ZeroShotAgent (MRKL)

```python
# libs/langchain/langchain_classic/agents/mrkl/base.py:45-177

class ZeroShotAgent(Agent):
    """Agent for zero-shot tool use."""

    output_parser: AgentOutputParser = Field(default_factory=MRKLOutputParser)

    @property
    def observation_prefix(self) -> str:
        return "Observation: "

    @property
    def llm_prefix(self) -> str:
        return "Thought:"

    @classmethod
    def _get_default_output_parser(cls) -> MRKLOutputParser:
        return MRKLOutputParser()
```

### ReAct Agent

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
    """
    Create ReAct agent.

    Based on paper: "ReAct: Synergizing Reasoning and Acting"
    """
    # Default stop at observation
    if stop_sequence is True:
        stop = ["\nObservation"]
    elif stop_sequence is False:
        stop = None
    else:
        stop = stop_sequence

    # Build runnable pipeline
    agent = (
        RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_log_to_messages(
                x["intermediate_steps"]
            )
        )
        | prompt
        | llm.bind(stop=stop)
        | (output_parser or ReActOutputParser())
    )

    return agent
```

### OpenAI Functions Agent

```python
# libs/langchain/langchain_classic/agents/openai_functions_agent/base.py

def create_openai_functions_agent(
    llm: BaseChatModel,
    tools: Sequence[BaseTool],
    prompt: ChatPromptTemplate,
) -> Runnable:
    """Create agent using OpenAI function calling."""
    # Bind tools to model
    llm_with_tools = llm.bind_tools(tools)

    agent = (
        RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_to_openai_function_messages(
                x["intermediate_steps"]
            )
        )
        | prompt
        | llm_with_tools
        | OpenAIFunctionsAgentOutputParser()
    )

    return agent
```

---

## State Flow Diagram

```mermaid
stateDiagram-v2
    [*] --> Initialize

    Initialize --> Plan: Start execution
    Plan --> ParseOutput: LLM generates response

    ParseOutput --> ExecuteTool: AgentAction parsed
    ParseOutput --> Finish: AgentFinish parsed
    ParseOutput --> HandleError: Parse error

    ExecuteTool --> UpdateState: Get observation
    UpdateState --> CheckLimits: Add to intermediate_steps

    CheckLimits --> Plan: Continue
    CheckLimits --> EarlySto: Max iterations/time

    HandleError --> UpdateState: Error as observation
    HandleError --> RaiseError: Unhandled error

    EarlySto: Force stop or generate
    EarlySto: Early Stopping

    EarlySto: --> Finish
    RaiseError --> [*]
    Finish --> [*]
```

---

## File References

| Component | File Path |
|-----------|-----------|
| AgentAction, AgentFinish, AgentStep | `libs/core/langchain_core/agents.py` |
| BaseSingleActionAgent | `libs/langchain/langchain_classic/agents/agent.py:55-219` |
| BaseMultiActionAgent | `libs/langchain/langchain_classic/agents/agent.py:221-358` |
| Agent base class | `libs/langchain/langchain_classic/agents/agent.py:360-540` |
| AgentExecutor | `libs/langchain/langchain_classic/agents/agent.py:1012-1200` |
| ZeroShotAgent | `libs/langchain/langchain_classic/agents/mrkl/base.py` |
| ReAct agent | `libs/langchain/langchain_classic/agents/react/agent.py` |
| OpenAI Functions agent | `libs/langchain/langchain_classic/agents/openai_functions_agent/base.py` |
| Output parsers | `libs/langchain/langchain_classic/agents/output_parsers/` |

---

## Key Takeaways

1. **Two-Level Architecture**: Core data structures (`AgentAction`, `AgentFinish`) separated from implementation (`Agent`, `AgentExecutor`)

2. **AgentExecutor as Orchestrator**: Manages the entire agent loop - planning, execution, state tracking, termination

3. **Template Method Pattern**: `Agent` base class provides skeleton, subclasses customize prompt/parser

4. **Factory Pattern**: `from_llm_and_tools()` simplifies agent creation from LLM and tools

5. **Flexible Termination**: Support for both iteration limits và time limits, với "force" hoặc "generate" stopping

6. **Error Resilience**: `handle_parsing_errors` cho phép retry với LLM feedback khi parse fails

7. **Multi-Action Support**: `BaseMultiActionAgent` enables parallel tool execution via `asyncio.gather()`
