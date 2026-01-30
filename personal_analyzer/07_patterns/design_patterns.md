# Design Patterns trong LangChain

## TL;DR

LangChain sử dụng nhiều design patterns: **Runnable** (Strategy + Composite), **Factory Method** (`from_llm_and_tools`), **Template Method** (Agent base classes), **Chain of Responsibility** (Callbacks), **Observer** (Event system).

---

## 1. Strategy + Composite Pattern (Runnable)

```mermaid
classDiagram
    class Runnable {
        <<interface>>
        +invoke()
        +pipe()
    }

    class RunnableSequence {
        +first: Runnable
        +middle: list[Runnable]
        +last: Runnable
    }

    class RunnableParallel {
        +branches: dict[str, Runnable]
    }

    class BaseChatModel
    class BasePromptTemplate
    class BaseOutputParser

    Runnable <|-- RunnableSequence
    Runnable <|-- RunnableParallel
    Runnable <|-- BaseChatModel
    Runnable <|-- BasePromptTemplate
    Runnable <|-- BaseOutputParser
```

**Composite**: Runnables compose into RunnableSequence/Parallel
**Strategy**: Different implementations (models, parsers) interchangeable

---

## 2. Factory Method Pattern

```python
# Agent factory
class ZeroShotAgent(Agent):
    @classmethod
    def from_llm_and_tools(
        cls,
        llm: BaseLanguageModel,
        tools: Sequence[BaseTool],
        **kwargs,
    ) -> "ZeroShotAgent":
        prompt = cls.create_prompt(tools)
        llm_chain = LLMChain(llm=llm, prompt=prompt)
        return cls(llm_chain=llm_chain, **kwargs)

# Tool factory
StructuredTool.from_function(func=my_function)

# Prompt factory
ChatPromptTemplate.from_messages([...])
```

---

## 3. Template Method Pattern

```python
# Base class defines skeleton, subclasses implement details
class BaseChatModel(ABC):
    def invoke(self, input, config=None, **kwargs):
        # Template: setup → execute → cleanup
        messages = self._convert_input(input)
        config = self._merge_config(config)

        # Hook for subclass
        result = self._generate(messages, **kwargs)

        return self._convert_output(result)

    @abstractmethod
    def _generate(self, messages, **kwargs):
        """Subclass implements actual generation."""
        pass
```

---

## 4. Chain of Responsibility (Callbacks)

```python
# Callbacks form a chain
class CallbackManager:
    def __init__(self, handlers: list[BaseCallbackHandler]):
        self.handlers = handlers

    def on_llm_start(self, serialized, prompts, **kwargs):
        # Each handler gets chance to process
        for handler in self.handlers:
            handler.on_llm_start(serialized, prompts, **kwargs)
```

---

## 5. Observer Pattern (Events)

```python
class BaseCallbackHandler:
    """Observer interface for LLM events."""

    def on_llm_start(self, **kwargs): pass
    def on_llm_end(self, **kwargs): pass
    def on_tool_start(self, **kwargs): pass
    def on_tool_end(self, **kwargs): pass

# Subscribe
model.invoke(input, config={"callbacks": [MyHandler()]})
```

---

## File References

| Pattern | Example Location |
|---------|------------------|
| Runnable (Strategy+Composite) | `libs/core/langchain_core/runnables/base.py` |
| Factory Method | `libs/langchain/langchain_classic/agents/agent.py` |
| Template Method | `libs/core/langchain_core/language_models/chat_models.py` |
| Chain of Responsibility | `libs/core/langchain_core/callbacks/manager.py` |
| Observer | `libs/core/langchain_core/callbacks/base.py` |

---

## Key Takeaways

1. **Runnable**: Core pattern enabling composition and interchangeability
2. **Factory Methods**: Simplify complex object creation
3. **Template Method**: Define skeleton, defer details to subclasses
4. **Callbacks**: Observer pattern for extensible event handling
