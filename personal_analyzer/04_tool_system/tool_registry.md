# Tool Registry và Management

## TL;DR

LangChain không có central registry - tools được passed trực tiếp vào agents/models. `BaseToolkit` groups related tools. Tool rendering qua `render_text_description()` cho LLM prompts. Model binding qua `model.bind_tools(tools)`.

---

## Tool Collection Patterns

### Direct Tool List

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def search(query: str) -> str:
    """Search the web."""
    return "results..."

@tool
def calculator(expression: str) -> str:
    """Calculate math expression."""
    return str(eval(expression))

# Pass tools directly
tools = [search, calculator]
model = ChatOpenAI().bind_tools(tools)
```

### BaseToolkit Pattern

```python
# libs/core/langchain_core/tools/base.py:1572-1586

class BaseToolkit(BaseModel, ABC):
    """Base class for collections of related tools."""

    @abstractmethod
    def get_tools(self) -> list[BaseTool]:
        """Return list of tools in this toolkit."""
```

**Example Implementation:**

```python
from langchain_core.tools import BaseToolkit, BaseTool

class DatabaseToolkit(BaseToolkit):
    """Tools for database operations."""

    db_connection: str

    def get_tools(self) -> list[BaseTool]:
        return [
            QueryTool(connection=self.db_connection),
            InsertTool(connection=self.db_connection),
            UpdateTool(connection=self.db_connection),
        ]

# Usage
toolkit = DatabaseToolkit(db_connection="postgresql://...")
tools = toolkit.get_tools()
```

---

## Tool Rendering for LLMs

### render_text_description()

```python
# libs/core/langchain_core/tools/render.py:13-38

def render_text_description(tools: list[BaseTool]) -> str:
    """Render tools as text for LLM prompts."""
    tool_strings = []
    for tool in tools:
        args_str = ""
        if tool.args_schema:
            args_str = f"({_get_args_signature(tool)})"
        tool_strings.append(f"{tool.name}{args_str} - {tool.description}")

    return "\n".join(tool_strings)
```

**Output Example:**

```
search(query: str) - Search the web for information
calculator(expression: str) - Calculate math expression
weather(city: str, unit: str = "celsius") - Get weather for city
```

### render_text_description_and_args()

```python
# libs/core/langchain_core/tools/render.py:41-67

def render_text_description_and_args(tools: list[BaseTool]) -> str:
    """Render tools with full schema information."""
    tool_strings = []
    for tool in tools:
        schema = tool.args_schema.model_json_schema() if tool.args_schema else {}
        tool_strings.append(
            f"{tool.name} - {tool.description}, args: {json.dumps(schema)}"
        )
    return "\n".join(tool_strings)
```

**Output Example:**

```
search - Search the web, args: {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
```

---

## Model Tool Binding

### bind_tools()

```python
# libs/core/langchain_core/language_models/chat_models.py:1521-1538

def bind_tools(
    self,
    tools: Sequence[dict | type | Callable | BaseTool],
    *,
    tool_choice: str | dict | None = None,
    **kwargs,
) -> Runnable:
    """Bind tools to model for function calling."""
    # Subclasses implement provider-specific binding
    raise NotImplementedError
```

**Usage:**

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4")
model_with_tools = model.bind_tools(
    tools=[search, calculator],
    tool_choice="auto",  # or "required", "none", specific tool
)

response = model_with_tools.invoke("What is 2+2?")
# response.tool_calls = [{"name": "calculator", "args": {"expression": "2+2"}}]
```

### Tool Choice Options

| Option | Behavior |
|--------|----------|
| `"auto"` | Model decides when to use tools |
| `"required"` | Model must use at least one tool |
| `"none"` | Model cannot use tools |
| `{"name": "tool_name"}` | Force specific tool |

---

## Retriever as Tool

```python
# libs/core/langchain_core/tools/retriever.py:31-94

def create_retriever_tool(
    retriever: BaseRetriever,
    name: str,
    description: str,
    *,
    document_prompt: BasePromptTemplate | None = None,
    document_separator: str = "\n\n",
    response_format: Literal["content", "content_and_artifact"] = "content",
) -> Tool:
    """Wrap a retriever as a tool."""

    def _get_relevant_documents(query: str) -> str:
        docs = retriever.invoke(query)
        if document_prompt:
            return document_separator.join(
                document_prompt.format(page_content=d.page_content, **d.metadata)
                for d in docs
            )
        return document_separator.join(d.page_content for d in docs)

    return Tool(
        name=name,
        description=description,
        func=_get_relevant_documents,
        args_schema=RetrieverInput,  # query: str
    )
```

**Usage:**

```python
from langchain_core.tools import create_retriever_tool

retriever = vectorstore.as_retriever()
tool = create_retriever_tool(
    retriever,
    name="search_knowledge_base",
    description="Search for information in our knowledge base",
)
```

---

## Tool Name/Description Management

### Naming Best Practices

```python
# Good names - descriptive, lowercase, underscores
@tool
def search_web(query: str) -> str: ...

@tool
def get_weather(city: str) -> str: ...

@tool
def calculate_expression(expr: str) -> str: ...

# Avoid - vague, inconsistent
@tool
def search(q: str) -> str: ...  # Too generic

@tool
def GetWeather(city: str) -> str: ...  # Wrong case
```

### Description Best Practices

```python
@tool
def search_web(query: str) -> str:
    """Search the web for information about a topic.

    Use this when you need to find current information,
    news, or facts that may not be in your training data.

    Args:
        query: The search query - be specific for better results

    Returns:
        Search results as formatted text
    """
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseToolkit | `libs/core/langchain_core/tools/base.py:1572-1586` |
| render_text_description | `libs/core/langchain_core/tools/render.py:13-38` |
| create_retriever_tool | `libs/core/langchain_core/tools/retriever.py:31-94` |
| bind_tools | `libs/core/langchain_core/language_models/chat_models.py:1521-1538` |

---

## Key Takeaways

1. **No Central Registry**: Tools passed directly to agents/models

2. **BaseToolkit**: Group related tools together

3. **Rendering**: `render_text_description()` formats tools for LLM prompts

4. **bind_tools()**: Attach tools to models for function calling

5. **Retriever Tool**: Easily wrap retrievers as tools
