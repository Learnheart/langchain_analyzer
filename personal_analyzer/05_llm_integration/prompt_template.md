# Hệ Thống Prompt Template

## TL;DR

LangChain có 2 loại prompt templates: **PromptTemplate** cho text models (string format) và **ChatPromptTemplate** cho chat models (message list). Templates support variable substitution, partial variables, và multiple format types (f-string, jinja2). All templates implement `Runnable` interface.

---

## Template Hierarchy

```mermaid
classDiagram
    class Runnable {
        +invoke(input) Output
    }

    class BasePromptTemplate {
        +input_variables: list[str]
        +partial_variables: dict
        +format_prompt() PromptValue
        +format() str | list
        +partial() BasePromptTemplate
    }

    class PromptTemplate {
        +template: str
        +template_format: str
        +from_template()
    }

    class ChatPromptTemplate {
        +messages: list[MessageTemplate]
        +from_messages()
        +from_template()
    }

    class MessagePromptTemplate {
        +prompt: BasePromptTemplate
        +format_messages()
    }

    Runnable <|-- BasePromptTemplate
    BasePromptTemplate <|-- PromptTemplate
    BasePromptTemplate <|-- ChatPromptTemplate
    BasePromptTemplate <|-- MessagePromptTemplate
```

---

## PromptTemplate (String-based)

```python
# libs/core/langchain_core/prompts/prompt.py

class PromptTemplate(StringPromptTemplate):
    """Template for string prompts."""

    template: str
    """The template string."""

    template_format: Literal["f-string", "mustache", "jinja2"] = "f-string"
    """Format type for variable substitution."""

    validate_template: bool = False
    """Whether to validate template on init."""

    @classmethod
    def from_template(
        cls,
        template: str,
        *,
        template_format: str = "f-string",
        partial_variables: dict | None = None,
        **kwargs,
    ) -> "PromptTemplate":
        """Create from template string."""
        # Auto-detect input variables from template
        input_variables = _get_input_variables(template, template_format)
        return cls(
            template=template,
            input_variables=input_variables,
            template_format=template_format,
            partial_variables=partial_variables or {},
            **kwargs,
        )

    def format(self, **kwargs) -> str:
        """Format template with variables."""
        merged = {**self.partial_variables, **kwargs}
        return _render_template(self.template, self.template_format, merged)
```

**Examples:**

```python
from langchain_core.prompts import PromptTemplate

# Simple f-string
prompt = PromptTemplate.from_template("Say {word} in {language}")
result = prompt.format(word="hello", language="French")
# "Say hello in French"

# With partial variables
prompt = PromptTemplate.from_template(
    "Translate to {language}: {text}",
    partial_variables={"language": "Spanish"}
)
result = prompt.format(text="Hello")
# "Translate to Spanish: Hello"

# Jinja2 template
prompt = PromptTemplate.from_template(
    "{% for item in items %}* {{ item }}\n{% endfor %}",
    template_format="jinja2"
)
```

---

## ChatPromptTemplate

```python
# libs/core/langchain_core/prompts/chat.py

class ChatPromptTemplate(BaseChatPromptTemplate):
    """Template for chat prompts (message lists)."""

    messages: list[MessageLike]
    """List of message templates."""

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[MessageLikeRepresentation],
        *,
        template_format: str = "f-string",
    ) -> "ChatPromptTemplate":
        """Create from message specifications.

        Message formats:
        - ("system", "template")
        - ("human", "template")
        - ("ai", "template")
        - ("placeholder", "{variable}")
        - BaseMessage instance
        - MessagePromptTemplate instance
        """

    @classmethod
    def from_template(cls, template: str, **kwargs) -> "ChatPromptTemplate":
        """Create single-message chat prompt."""
        return cls.from_messages([("human", template)], **kwargs)

    def format_messages(self, **kwargs) -> list[BaseMessage]:
        """Format to message list."""
        result = []
        for message_template in self.messages:
            if isinstance(message_template, BaseMessage):
                result.append(message_template)
            elif hasattr(message_template, "format_messages"):
                result.extend(message_template.format_messages(**kwargs))
            else:
                # Tuple format
                role, template = message_template
                formatted = template.format(**kwargs)
                result.append(_create_message(role, formatted))
        return result
```

**Examples:**

```python
from langchain_core.prompts import ChatPromptTemplate

# From message tuples
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {role}."),
    ("human", "{question}"),
])

messages = prompt.format_messages(role="assistant", question="What is AI?")
# [SystemMessage(content="You are a helpful assistant."),
#  HumanMessage(content="What is AI?")]

# With placeholder for dynamic messages
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("placeholder", "{history}"),  # Insert message list
    ("human", "{input}"),
])
```

---

## Message Templates

### System/Human/AI Templates

```python
# libs/core/langchain_core/prompts/chat.py

class SystemMessagePromptTemplate(BaseStringMessagePromptTemplate):
    """Template for system messages."""

    def format_messages(self, **kwargs) -> list[SystemMessage]:
        return [SystemMessage(content=self.prompt.format(**kwargs))]

class HumanMessagePromptTemplate(BaseStringMessagePromptTemplate):
    """Template for human messages."""

    def format_messages(self, **kwargs) -> list[HumanMessage]:
        return [HumanMessage(content=self.prompt.format(**kwargs))]

class AIMessagePromptTemplate(BaseStringMessagePromptTemplate):
    """Template for AI messages."""

    def format_messages(self, **kwargs) -> list[AIMessage]:
        return [AIMessage(content=self.prompt.format(**kwargs))]
```

### MessagesPlaceholder

```python
class MessagesPlaceholder(BaseMessagePromptTemplate):
    """Placeholder for inserting message sequences."""

    variable_name: str
    """Name of variable containing messages."""

    optional: bool = False
    """If True, missing variable is OK."""

    def format_messages(self, **kwargs) -> list[BaseMessage]:
        value = kwargs.get(self.variable_name)
        if value is None:
            if self.optional:
                return []
            raise ValueError(f"Variable {self.variable_name} not provided")
        return list(value)
```

**Usage:**

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history"),  # Insert previous messages
    ("human", "{input}"),
])

messages = prompt.format_messages(
    chat_history=[
        HumanMessage(content="Hi"),
        AIMessage(content="Hello!"),
    ],
    input="How are you?",
)
```

---

## Few-Shot Prompts

```python
# libs/core/langchain_core/prompts/few_shot.py

class FewShotPromptTemplate(StringPromptTemplate):
    """Template with examples."""

    examples: list[dict] | None = None
    """Static examples."""

    example_selector: BaseExampleSelector | None = None
    """Dynamic example selection."""

    example_prompt: PromptTemplate
    """Template for formatting each example."""

    prefix: str = ""
    """Text before examples."""

    suffix: str = ""
    """Text after examples."""

    example_separator: str = "\n\n"
    """Separator between examples."""

    def format(self, **kwargs) -> str:
        # Get examples
        if self.example_selector:
            examples = self.example_selector.select_examples(kwargs)
        else:
            examples = self.examples or []

        # Format examples
        example_strings = [
            self.example_prompt.format(**ex)
            for ex in examples
        ]

        # Combine
        pieces = [self.prefix]
        pieces.extend(example_strings)
        pieces.append(self.suffix.format(**kwargs))
        return self.example_separator.join(pieces)
```

**Usage:**

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

example_prompt = PromptTemplate.from_template(
    "Input: {input}\nOutput: {output}"
)

few_shot = FewShotPromptTemplate(
    examples=[
        {"input": "2+2", "output": "4"},
        {"input": "3*3", "output": "9"},
    ],
    example_prompt=example_prompt,
    prefix="Calculate the following:",
    suffix="Input: {input}\nOutput:",
)

result = few_shot.format(input="5+5")
# "Calculate the following:
# Input: 2+2
# Output: 4
#
# Input: 3*3
# Output: 9
#
# Input: 5+5
# Output:"
```

---

## LCEL Integration

Templates are Runnables, composable with `|`:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a translator."),
    ("human", "Translate to {language}: {text}"),
])

chain = prompt | ChatOpenAI() | StrOutputParser()

result = chain.invoke({"language": "French", "text": "Hello"})
# "Bonjour"
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BasePromptTemplate | `libs/core/langchain_core/prompts/base.py` |
| PromptTemplate | `libs/core/langchain_core/prompts/prompt.py` |
| ChatPromptTemplate | `libs/core/langchain_core/prompts/chat.py` |
| MessagesPlaceholder | `libs/core/langchain_core/prompts/chat.py` |
| FewShotPromptTemplate | `libs/core/langchain_core/prompts/few_shot.py` |

---

## Key Takeaways

1. **Two Types**: PromptTemplate (strings) vs ChatPromptTemplate (messages)

2. **Auto Variable Detection**: `from_template()` extracts variables automatically

3. **Partial Variables**: Pre-fill some variables, fill rest later

4. **MessagesPlaceholder**: Insert dynamic message lists (e.g., chat history)

5. **Runnable Interface**: Templates composable with models via `|` operator
