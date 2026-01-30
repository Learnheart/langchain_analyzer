# Output Parser System

## TL;DR

Output parsers convert LLM output thành structured data: **StrOutputParser** (string extraction), **JsonOutputParser** (JSON parsing), **PydanticOutputParser** (Pydantic validation). All parsers implement `Runnable` interface và support streaming với partial results.

---

## Parser Hierarchy

```mermaid
classDiagram
    class Runnable {
        +invoke()
        +stream()
    }

    class BaseOutputParser {
        +parse(text) T
        +parse_with_prompt(text, prompt) T
        +get_format_instructions() str
    }

    class BaseTransformOutputParser {
        +transform(input) Iterator
    }

    class StrOutputParser {
        +parse(text) str
    }

    class JsonOutputParser {
        +pydantic_object: type
        +parse(text) dict
    }

    class PydanticOutputParser {
        +pydantic_object: type
        +parse(text) BaseModel
    }

    Runnable <|-- BaseOutputParser
    BaseOutputParser <|-- BaseTransformOutputParser
    BaseTransformOutputParser <|-- StrOutputParser
    BaseTransformOutputParser <|-- JsonOutputParser
    JsonOutputParser <|-- PydanticOutputParser
```

---

## StrOutputParser

Simplest parser - extract string content:

```python
# libs/core/langchain_core/output_parsers/string.py

class StrOutputParser(BaseTransformOutputParser[str]):
    """Extract text from AIMessage."""

    def parse(self, text: str) -> str:
        """Return text as-is."""
        return text

    def _transform(
        self,
        input: Iterator[str | BaseMessage],
    ) -> Iterator[str]:
        """Stream text chunks."""
        for chunk in input:
            if isinstance(chunk, BaseMessage):
                yield chunk.content
            else:
                yield chunk
```

**Usage:**

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
chain = prompt | model | parser

result = chain.invoke({"input": "Hello"})
# "Hello, how can I help you?"
```

---

## JsonOutputParser

Parse JSON from LLM output:

```python
# libs/core/langchain_core/output_parsers/json.py

class JsonOutputParser(BaseCumulativeTransformOutputParser[Any]):
    """Parse JSON from text output."""

    pydantic_object: type[BaseModel] | None = None
    """Optional Pydantic model for validation."""

    def parse_result(
        self,
        result: list[Generation],
        *,
        partial: bool = False,
    ) -> Any:
        text = result[0].text

        # Extract JSON from markdown code block
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]

        # Parse JSON
        if partial:
            return parse_partial_json(text)
        else:
            return json.loads(text)

    def get_format_instructions(self) -> str:
        """Instructions for LLM to output JSON."""
        if self.pydantic_object:
            schema = self.pydantic_object.model_json_schema()
            return f"Output as JSON matching schema:\n{json.dumps(schema, indent=2)}"
        return "Output as valid JSON."
```

**Usage:**

```python
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

parser = JsonOutputParser(pydantic_object=Person)

# Get format instructions for prompt
instructions = parser.get_format_instructions()
# "Output as JSON matching schema:
# {"properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}"

# Parse response
result = parser.parse('{"name": "Alice", "age": 30}')
# {"name": "Alice", "age": 30}
```

---

## PydanticOutputParser

Parse and validate with Pydantic:

```python
# libs/core/langchain_core/output_parsers/pydantic.py

class PydanticOutputParser(JsonOutputParser, Generic[TBaseModel]):
    """Parse JSON and validate with Pydantic model."""

    pydantic_object: type[TBaseModel]
    """Required Pydantic model class."""

    def parse_result(
        self,
        result: list[Generation],
        *,
        partial: bool = False,
    ) -> TBaseModel | None:
        # Parse JSON
        json_object = super().parse_result(result, partial=partial)

        if partial and json_object is None:
            return None

        # Validate with Pydantic
        return self._parse_obj(json_object)

    def _parse_obj(self, obj: dict) -> TBaseModel:
        try:
            return self.pydantic_object.model_validate(obj)
        except ValidationError as e:
            raise self._parser_exception(e, obj)

    def _parser_exception(
        self,
        e: Exception,
        json_object: dict,
    ) -> OutputParserException:
        json_string = json.dumps(json_object)
        name = self.pydantic_object.__name__
        msg = f"Failed to parse {name} from {json_string}. Got: {e}"
        return OutputParserException(msg, llm_output=json_string)

    def get_format_instructions(self) -> str:
        schema = self.pydantic_object.model_json_schema()
        return f"""Output as JSON matching this schema:
{json.dumps(schema, indent=2)}

Important:
- Output ONLY valid JSON, no additional text
- All required fields must be present
"""
```

**Usage:**

```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Movie(BaseModel):
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")
    genres: list[str] = Field(description="List of genres")

parser = PydanticOutputParser(pydantic_object=Movie)

# Include instructions in prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract movie information.\n{format_instructions}"),
    ("human", "{query}"),
])

chain = prompt | model | parser

movie = chain.invoke({
    "query": "Tell me about The Matrix",
    "format_instructions": parser.get_format_instructions(),
})
# Movie(title="The Matrix", year=1999, genres=["Sci-Fi", "Action"])
```

---

## Streaming Support

### BaseCumulativeTransformOutputParser

For parsers that need to accumulate chunks:

```python
# libs/core/langchain_core/output_parsers/transform.py

class BaseCumulativeTransformOutputParser(BaseTransformOutputParser[T]):
    """Parser that accumulates chunks for progressive parsing."""

    diff: bool = False
    """If True, yield JSONPatch diffs instead of full objects."""

    def _transform(
        self,
        input: Iterator[str | BaseMessage],
    ) -> Iterator[Any]:
        accumulated = ""
        prev_parsed = None

        for chunk in input:
            # Accumulate text
            if isinstance(chunk, BaseMessage):
                accumulated += chunk.content
            else:
                accumulated += chunk

            # Try parsing
            try:
                parsed = self.parse_result(
                    [Generation(text=accumulated)],
                    partial=True,
                )
            except Exception:
                continue

            if parsed is None:
                continue

            # Yield result
            if self.diff and prev_parsed is not None:
                # Yield JSONPatch diff
                yield jsonpatch.make_patch(prev_parsed, parsed).patch
            else:
                yield parsed

            prev_parsed = parsed
```

**Streaming Usage:**

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()
chain = prompt | model | parser

# Stream partial JSON objects
for partial in chain.stream({"input": "List 3 colors"}):
    print(partial)
    # {"colors": ["red"]}
    # {"colors": ["red", "blue"]}
    # {"colors": ["red", "blue", "green"]}
```

---

## Tool Output Parsers

For parsing function/tool call outputs:

```python
# libs/core/langchain_core/output_parsers/openai_tools.py

class JsonOutputToolsParser(BaseGenerationOutputParser):
    """Parse tool calls from model output."""

    first_tool_only: bool = False
    """Return only first tool call."""

    def parse_result(
        self,
        result: list[ChatGeneration],
        *,
        partial: bool = False,
    ) -> list[dict] | dict:
        message = result[0].message

        tool_calls = message.tool_calls
        if not tool_calls:
            return [] if not self.first_tool_only else {}

        if self.first_tool_only:
            return tool_calls[0]

        return tool_calls

class PydanticToolsParser(JsonOutputToolsParser):
    """Parse tool calls into Pydantic objects."""

    tools: list[type[BaseModel]]
    """List of Pydantic models for validation."""

    def parse_result(self, result, *, partial=False):
        tool_calls = super().parse_result(result, partial=partial)

        # Validate each tool call
        parsed = []
        for call in tool_calls:
            for tool_cls in self.tools:
                if tool_cls.__name__ == call["name"]:
                    parsed.append(tool_cls.model_validate(call["args"]))
                    break

        return parsed[0] if self.first_tool_only else parsed
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseOutputParser | `libs/core/langchain_core/output_parsers/base.py` |
| StrOutputParser | `libs/core/langchain_core/output_parsers/string.py` |
| JsonOutputParser | `libs/core/langchain_core/output_parsers/json.py` |
| PydanticOutputParser | `libs/core/langchain_core/output_parsers/pydantic.py` |
| Transform parsers | `libs/core/langchain_core/output_parsers/transform.py` |
| Tool parsers | `libs/core/langchain_core/output_parsers/openai_tools.py` |

---

## Key Takeaways

1. **Runnable Interface**: All parsers composable với `|` operator

2. **Format Instructions**: `get_format_instructions()` generates prompts for LLM

3. **Streaming Support**: `BaseCumulativeTransformOutputParser` enables partial parsing

4. **Pydantic Validation**: `PydanticOutputParser` validates against schema

5. **Tool Parsing**: Specialized parsers for function calling outputs
