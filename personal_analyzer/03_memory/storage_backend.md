# Storage Backends cho Memory

## TL;DR

LangChain memory sử dụng `BaseChatMessageHistory` làm storage abstraction. Built-in có `InMemoryChatMessageHistory`, và nhiều backends khác trong `langchain-community`: Redis, PostgreSQL, MongoDB, SQLite, etc. Entity memory có riêng `BaseEntityStore` với Redis, SQLite implementations.

---

## Storage Architecture

```mermaid
graph TB
    subgraph "Memory Layer"
        MEM[Memory Types<br/>Buffer, Summary, Entity...]
    end

    subgraph "Storage Abstraction"
        BCMH[BaseChatMessageHistory]
        BES[BaseEntityStore]
    end

    subgraph "Backends"
        subgraph "Built-in"
            INMEM[InMemoryChatMessageHistory]
            INMEM_E[InMemoryEntityStore]
        end

        subgraph "Community"
            REDIS[RedisChatMessageHistory]
            REDIS_E[RedisEntityStore]
            PG[PostgresChatMessageHistory]
            MONGO[MongoDBChatMessageHistory]
            SQL[SQLChatMessageHistory]
            SQLITE_E[SQLiteEntityStore]
        end
    end

    MEM --> BCMH
    MEM --> BES

    BCMH --> INMEM
    BCMH --> REDIS
    BCMH --> PG
    BCMH --> MONGO
    BCMH --> SQL

    BES --> INMEM_E
    BES --> REDIS_E
    BES --> SQLITE_E
```

---

## BaseChatMessageHistory Interface

```python
# libs/core/langchain_core/chat_history.py

class BaseChatMessageHistory(ABC):
    """Abstract base for message history storage."""

    messages: list[BaseMessage]
    """Message list - can be property or attribute."""

    @abstractmethod
    def add_message(self, message: BaseMessage) -> None:
        """Add a single message."""
        raise NotImplementedError

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Add multiple messages. Override for efficiency."""
        for message in messages:
            self.add_message(message)

    def add_user_message(self, message: str | HumanMessage) -> None:
        """Convenience method for user messages."""
        if isinstance(message, HumanMessage):
            self.add_message(message)
        else:
            self.add_message(HumanMessage(content=message))

    def add_ai_message(self, message: str | AIMessage) -> None:
        """Convenience method for AI messages."""
        if isinstance(message, AIMessage):
            self.add_message(message)
        else:
            self.add_message(AIMessage(content=message))

    @abstractmethod
    def clear(self) -> None:
        """Clear all messages."""
        raise NotImplementedError

    # Async variants
    async def aget_messages(self) -> list[BaseMessage]:
        return self.messages

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        return await run_in_executor(None, self.add_messages, messages)

    async def aclear(self) -> None:
        return await run_in_executor(None, self.clear)
```

---

## InMemoryChatMessageHistory (Built-in)

```python
# libs/core/langchain_core/chat_history.py

class InMemoryChatMessageHistory(BaseChatMessageHistory, BaseModel):
    """In-memory message history using Python list."""

    messages: list[BaseMessage] = Field(default_factory=list)

    def add_message(self, message: BaseMessage) -> None:
        """Append message to list."""
        self.messages.append(message)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Extend list with messages."""
        self.messages.extend(messages)

    def clear(self) -> None:
        """Clear the list."""
        self.messages = []
```

**Use Case:** Testing, development, single-session apps.

**Example:**

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

history = InMemoryChatMessageHistory()
history.add_user_message("Hello")
history.add_ai_message("Hi there!")

print(history.messages)
# [HumanMessage(content='Hello'), AIMessage(content='Hi there!')]
```

---

## BaseChatMemory Wrapper

```python
# libs/langchain/langchain_classic/memory/chat_memory.py

class BaseChatMemory(BaseMemory, ABC):
    """Base class wrapping ChatMessageHistory with memory interface."""

    chat_memory: BaseChatMessageHistory = Field(
        default_factory=ChatMessageHistory  # InMemoryChatMessageHistory
    )
    """Backend storage for messages."""

    output_key: str | None = None
    input_key: str | None = None
    return_messages: bool = False
    """Return as message list vs formatted string."""

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        """Save conversation turn to chat_memory."""
        input_str, output_str = self._get_input_output(inputs, outputs)
        self.chat_memory.add_user_message(input_str)
        self.chat_memory.add_ai_message(output_str)

    async def asave_context(
        self, inputs: dict[str, Any], outputs: dict[str, str]
    ) -> None:
        """Async save."""
        input_str, output_str = self._get_input_output(inputs, outputs)
        await self.chat_memory.aadd_messages([
            HumanMessage(content=input_str),
            AIMessage(content=output_str),
        ])

    def clear(self) -> None:
        """Clear the chat memory."""
        self.chat_memory.clear()

    def _get_input_output(
        self, inputs: dict[str, Any], outputs: dict[str, str]
    ) -> tuple[str, str]:
        """Extract input and output strings."""
        if self.input_key is None:
            prompt_input_key = get_prompt_input_key(inputs, self.memory_variables)
        else:
            prompt_input_key = self.input_key
        input_str = inputs[prompt_input_key]

        if self.output_key is None:
            output_key = list(outputs.keys())[0]
        else:
            output_key = self.output_key
        output_str = outputs[output_key]

        return input_str, output_str
```

---

## Redis Backend

```python
# langchain_community/chat_message_histories/redis.py

class RedisChatMessageHistory(BaseChatMessageHistory):
    """Redis-backed chat message history."""

    def __init__(
        self,
        session_id: str,
        url: str = "redis://localhost:6379",
        key_prefix: str = "message_store:",
        ttl: int | None = None,
    ):
        self.session_id = session_id
        self.key_prefix = key_prefix
        self.ttl = ttl
        self.redis_client = redis.from_url(url)

    @property
    def key(self) -> str:
        """Redis key for this session."""
        return f"{self.key_prefix}{self.session_id}"

    @property
    def messages(self) -> list[BaseMessage]:
        """Load messages from Redis."""
        items = self.redis_client.lrange(self.key, 0, -1)
        messages = []
        for item in items:
            data = json.loads(item)
            messages.append(messages_from_dict([data])[0])
        return messages

    def add_message(self, message: BaseMessage) -> None:
        """Append message to Redis list."""
        self.redis_client.rpush(self.key, json.dumps(message_to_dict(message)))
        if self.ttl:
            self.redis_client.expire(self.key, self.ttl)

    def clear(self) -> None:
        """Delete Redis key."""
        self.redis_client.delete(self.key)
```

**Use Case:** Production apps needing persistence và multiple instances.

**Example:**

```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

history = RedisChatMessageHistory(
    session_id="user-123",
    url="redis://localhost:6379",
    ttl=3600,  # 1 hour TTL
)
```

---

## PostgreSQL Backend

```python
# langchain_community/chat_message_histories/postgres.py

class PostgresChatMessageHistory(BaseChatMessageHistory):
    """PostgreSQL-backed chat message history."""

    def __init__(
        self,
        session_id: str,
        connection_string: str,
        table_name: str = "message_store",
    ):
        self.session_id = session_id
        self.table_name = table_name
        self.connection_string = connection_string
        self._create_table_if_not_exists()

    def _create_table_if_not_exists(self) -> None:
        """Create messages table."""
        with psycopg2.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        id SERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        message JSONB NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_session_id
                    ON {self.table_name} (session_id)
                """)

    @property
    def messages(self) -> list[BaseMessage]:
        """Load messages from PostgreSQL."""
        with psycopg2.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT message FROM {self.table_name} "
                    f"WHERE session_id = %s ORDER BY created_at",
                    (self.session_id,)
                )
                rows = cur.fetchall()
                return [messages_from_dict([row[0]])[0] for row in rows]

    def add_message(self, message: BaseMessage) -> None:
        """Insert message into PostgreSQL."""
        with psycopg2.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"INSERT INTO {self.table_name} (session_id, message) "
                    f"VALUES (%s, %s)",
                    (self.session_id, json.dumps(message_to_dict(message)))
                )

    def clear(self) -> None:
        """Delete session messages."""
        with psycopg2.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self.table_name} WHERE session_id = %s",
                    (self.session_id,)
                )
```

---

## MongoDB Backend

```python
# langchain_community/chat_message_histories/mongodb.py

class MongoDBChatMessageHistory(BaseChatMessageHistory):
    """MongoDB-backed chat message history."""

    def __init__(
        self,
        session_id: str,
        connection_string: str,
        database_name: str = "chat_history",
        collection_name: str = "messages",
    ):
        self.session_id = session_id
        self.client = MongoClient(connection_string)
        self.db = self.client[database_name]
        self.collection = self.db[collection_name]

    @property
    def messages(self) -> list[BaseMessage]:
        """Load messages from MongoDB."""
        cursor = self.collection.find(
            {"session_id": self.session_id}
        ).sort("timestamp", 1)

        return [
            messages_from_dict([doc["message"]])[0]
            for doc in cursor
        ]

    def add_message(self, message: BaseMessage) -> None:
        """Insert message into MongoDB."""
        self.collection.insert_one({
            "session_id": self.session_id,
            "message": message_to_dict(message),
            "timestamp": datetime.utcnow(),
        })

    def clear(self) -> None:
        """Delete session messages."""
        self.collection.delete_many({"session_id": self.session_id})
```

---

## Entity Store Backends

### BaseEntityStore Interface

```python
# libs/langchain/langchain_classic/memory/entity.py

class BaseEntityStore(ABC):
    """Abstract base for entity key-value storage."""

    @abstractmethod
    def get(self, key: str, default: str | None = None) -> str | None:
        """Get entity summary by key."""

    @abstractmethod
    def set(self, key: str, value: str | None) -> None:
        """Set entity summary."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete entity."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if entity exists."""

    @abstractmethod
    def clear(self) -> None:
        """Clear all entities."""
```

### InMemoryEntityStore

```python
class InMemoryEntityStore(BaseEntityStore):
    """Simple in-memory entity store."""

    store: dict[str, str | None] = {}

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.store.get(key, default)

    def set(self, key: str, value: str | None) -> None:
        self.store[key] = value

    def delete(self, key: str) -> None:
        if key in self.store:
            del self.store[key]

    def exists(self, key: str) -> bool:
        return key in self.store

    def clear(self) -> None:
        self.store = {}
```

### RedisEntityStore

```python
class RedisEntityStore(BaseEntityStore):
    """Redis-backed entity store with TTL."""

    def __init__(
        self,
        session_id: str = "default",
        url: str = "redis://localhost:6379",
        key_prefix: str = "memory_store",
        ttl: int = 60 * 60 * 24,  # 1 day
        recall_ttl: int = 60 * 60 * 24 * 3,  # 3 days
    ):
        self.redis_client = redis.from_url(url)
        self.session_id = session_id
        self.key_prefix = key_prefix
        self.ttl = ttl
        self.recall_ttl = recall_ttl

    @property
    def full_key_prefix(self) -> str:
        return f"{self.key_prefix}:{self.session_id}"

    def get(self, key: str, default: str | None = None) -> str | None:
        res = self.redis_client.get(f"{self.full_key_prefix}:{key}")
        if res:
            # Extend TTL on access
            self.redis_client.expire(
                f"{self.full_key_prefix}:{key}",
                self.recall_ttl
            )
            return res.decode()
        return default

    def set(self, key: str, value: str | None) -> None:
        if value is None:
            self.delete(key)
            return
        self.redis_client.set(
            f"{self.full_key_prefix}:{key}",
            value,
            ex=self.ttl,
        )

    def delete(self, key: str) -> None:
        self.redis_client.delete(f"{self.full_key_prefix}:{key}")

    def exists(self, key: str) -> bool:
        return bool(self.redis_client.exists(f"{self.full_key_prefix}:{key}"))

    def clear(self) -> None:
        # Use SCAN to find and delete all matching keys
        cursor = 0
        while True:
            cursor, keys = self.redis_client.scan(
                cursor,
                match=f"{self.full_key_prefix}:*",
            )
            for key in keys:
                self.redis_client.delete(key)
            if cursor == 0:
                break
```

### SQLiteEntityStore

```python
class SQLiteEntityStore(BaseEntityStore):
    """SQLite-backed entity store."""

    def __init__(
        self,
        session_id: str = "default",
        db_file: str = "entities.db",
        table_name: str = "memory_store",
    ):
        # Validate table name (prevent SQL injection)
        if not table_name.isidentifier():
            raise ValueError("Invalid table name")

        self.conn = sqlite3.connect(db_file, check_same_thread=False)
        self.session_id = session_id
        self.table_name = table_name
        self._create_table()

    def _create_table(self) -> None:
        with self.conn:
            self.conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)

    @property
    def full_key_prefix(self) -> str:
        return f"{self.session_id}:"

    def get(self, key: str, default: str | None = None) -> str | None:
        cursor = self.conn.execute(
            f"SELECT value FROM {self.table_name} WHERE key = ?",
            (f"{self.full_key_prefix}{key}",)
        )
        row = cursor.fetchone()
        return row[0] if row else default

    def set(self, key: str, value: str | None) -> None:
        if value is None:
            self.delete(key)
            return
        with self.conn:
            self.conn.execute(
                f"""
                INSERT OR REPLACE INTO {self.table_name} (key, value)
                VALUES (?, ?)
                """,
                (f"{self.full_key_prefix}{key}", value)
            )

    def delete(self, key: str) -> None:
        with self.conn:
            self.conn.execute(
                f"DELETE FROM {self.table_name} WHERE key = ?",
                (f"{self.full_key_prefix}{key}",)
            )

    def clear(self) -> None:
        with self.conn:
            self.conn.execute(
                f"DELETE FROM {self.table_name} WHERE key LIKE ?",
                (f"{self.full_key_prefix}%",)
            )
```

---

## Backend Comparison

| Backend | Persistence | Multi-Instance | TTL Support | Performance | Use Case |
|---------|-------------|----------------|-------------|-------------|----------|
| InMemory | ❌ | ❌ | ❌ | ⚡⚡⚡ | Testing, single session |
| Redis | ✅ | ✅ | ✅ | ⚡⚡⚡ | Production, real-time |
| PostgreSQL | ✅ | ✅ | Via trigger | ⚡⚡ | ACID required, analytics |
| MongoDB | ✅ | ✅ | Via TTL index | ⚡⚡ | Flexible schema |
| SQLite | ✅ | ❌ | ❌ | ⚡⚡ | Local apps, embedded |
| DynamoDB | ✅ | ✅ | ✅ | ⚡⚡ | AWS serverless |

---

## Custom Backend Implementation

```python
class CustomChatMessageHistory(BaseChatMessageHistory):
    """Custom backend example."""

    def __init__(self, session_id: str, client: MyDatabaseClient):
        self.session_id = session_id
        self.client = client

    @property
    def messages(self) -> list[BaseMessage]:
        """Required: Load messages."""
        rows = self.client.query(
            "SELECT type, content FROM messages WHERE session=?",
            self.session_id
        )
        return [
            HumanMessage(content=r["content"]) if r["type"] == "human"
            else AIMessage(content=r["content"])
            for r in rows
        ]

    def add_message(self, message: BaseMessage) -> None:
        """Required: Add single message."""
        self.client.insert(
            "INSERT INTO messages (session, type, content) VALUES (?, ?, ?)",
            self.session_id,
            "human" if isinstance(message, HumanMessage) else "ai",
            message.content,
        )

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Optional: Efficient batch add."""
        # Use batch insert for better performance
        self.client.batch_insert(
            "INSERT INTO messages (session, type, content) VALUES (?, ?, ?)",
            [
                (self.session_id, "human" if isinstance(m, HumanMessage) else "ai", m.content)
                for m in messages
            ]
        )

    def clear(self) -> None:
        """Required: Clear messages."""
        self.client.delete(
            "DELETE FROM messages WHERE session=?",
            self.session_id
        )
```

---

## File References

| Component | File Path |
|-----------|-----------|
| BaseChatMessageHistory | `libs/core/langchain_core/chat_history.py` |
| InMemoryChatMessageHistory | `libs/core/langchain_core/chat_history.py` |
| BaseChatMemory | `libs/langchain/langchain_classic/memory/chat_memory.py` |
| BaseEntityStore | `libs/langchain/langchain_classic/memory/entity.py` |
| InMemoryEntityStore | `libs/langchain/langchain_classic/memory/entity.py` |
| RedisEntityStore | `libs/langchain/langchain_classic/memory/entity.py` |
| SQLiteEntityStore | `libs/langchain/langchain_classic/memory/entity.py` |
| Community backends | `langchain_community/chat_message_histories/` |

---

## Key Takeaways

1. **Two Storage Abstractions**: `BaseChatMessageHistory` cho messages, `BaseEntityStore` cho entity data

2. **Built-in Options**: InMemory variants trong core package, no external dependencies

3. **Community Backends**: Redis, PostgreSQL, MongoDB, etc. trong separate `langchain-community` package

4. **Session-Based**: Tất cả backends sử dụng `session_id` để isolate data

5. **Async Support**: Base classes cung cấp async methods, backends có thể override

6. **TTL Support**: Redis backends support automatic expiration

7. **Custom Implementation**: Chỉ cần implement 3-4 abstract methods để create custom backend
