"""Async SQLite storage for Pydantic models."""

import asyncio
from contextlib import asynccontextmanager
from datetime import date, datetime
import json
from pathlib import Path
import types
import typing
from typing import TYPE_CHECKING, Annotated, Any, Self, Union, cast, get_args, get_origin

from pydantic import AwareDatetime, BaseModel, Secret, SecretBytes, SecretStr, TypeAdapter
from pydantic_core import PydanticUndefined, to_jsonable_python

from schemez.helpers import unique_name


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator, Sequence

    import aiosqlite

# see https://github.com/koaning/diskdantic/tree/main/src/diskdantic for file-backed

# SQLite type mapping for Python types
TYPE_MAP: dict[type, str] = {
    str: "TEXT",
    int: "INTEGER",
    float: "REAL",
    bool: "INTEGER",
    bytes: "BLOB",
    datetime: "TEXT",
    date: "TEXT",
}

META_TABLE = "_model_meta"
DEFAULT_PK_COLUMN = "_rowid"


def _quote(identifier: str) -> str:
    """Quote an SQL identifier (table or column name)."""
    return '"' + identifier.replace('"', '""') + '"'


def _sql_literal(value: Any) -> str:
    """Format a serialized SQLite value as a SQL literal for `ALTER TABLE ... DEFAULT`."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, bytes):
        return f"X'{value.hex()}'"
    text = str(value).replace("'", "''")
    return f"'{text}'"


def _unwrap_annotation(annotation: Any) -> Any:
    """Unwrap `TypeAliasType`, `NewType`, and `Annotated`."""
    while True:
        if isinstance(annotation, typing.TypeAliasType):
            annotation = annotation.__value__
            continue
        if isinstance(annotation, typing.NewType):
            annotation = annotation.__supertype__
            continue
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
            continue
        return annotation


def _replace_aware_datetime(ann: Any, seen: set[type] | None = None) -> Any:  # noqa: PLR0911
    """Replace `AwareDatetime` with `datetime` in a reconstructed model and its nested models."""
    if seen is None:
        seen = set()
    if ann is AwareDatetime:
        return datetime
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        if ann not in seen:
            seen.add(ann)
            changed = False
            for field in ann.model_fields.values():
                new_ann = _replace_aware_datetime(field.annotation, seen)
                if new_ann is not field.annotation:
                    field.annotation = new_ann
                    changed = True
            if changed:
                ann.model_rebuild(force=True)
        return ann
    origin = get_origin(ann)
    args = get_args(ann)
    if not args or origin is None:
        return ann
    if origin is Annotated:
        new_inner = _replace_aware_datetime(args[0], seen)
        if new_inner is args[0]:
            return ann
        return Annotated[new_inner, *args[1:]]
    new_args = tuple(_replace_aware_datetime(a, seen) for a in args)
    if new_args == args:
        return ann
    if origin is Union or origin is types.UnionType:
        return Union[new_args]  # noqa: UP007
    if isinstance(ann, types.GenericAlias):
        return types.GenericAlias(origin, new_args)
    return origin[new_args]


def _get_sqlite_type(annotation: Any) -> tuple[str, bool]:
    """Get SQLite type and nullability from a Python type annotation.

    Returns:
        Tuple of (sqlite_type, is_nullable)
    """
    annotation = _unwrap_annotation(annotation)

    if annotation is Any or annotation is object or annotation is type(None):
        return "TEXT", True

    origin = get_origin(annotation)

    # Handle Optional (Union with None) / X | None
    if origin is type(None):
        return "TEXT", True

    args = get_args(annotation)

    # Check for Optional pattern: Union[X, None] or X | None
    if origin in {Union, types.UnionType} and type(None) in args:
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            inner_type, _ = _get_sqlite_type(non_none_args[0])
            return inner_type, True
        # Multiple non-None types -> JSON
        return "TEXT", True

    # Direct type lookup
    if annotation in TYPE_MAP:
        return TYPE_MAP[annotation], False

    # Complex types (list, dict, nested BaseModel, etc.) -> JSON
    return "TEXT", False


def _is_complex_type(annotation: Any) -> bool:
    """Check if a type needs JSON serialization."""
    annotation = _unwrap_annotation(annotation)
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Handle Optional
    if origin in {Union, types.UnionType} and type(None) in args:
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            return _is_complex_type(non_none_args[0])
        return True

    return annotation not in TYPE_MAP


def _dump_json(value: Any, annotation: Any) -> str:
    """JSON of a value with types only pydantic can dump."""
    adapter = TypeAdapter(annotation)
    text = json.dumps(adapter.dump_python(value, mode="json", by_alias=False))
    for secret in _iter_secrets(adapter.dump_python(value, by_alias=False)):
        # Unless a serializer of its own writes the value, only "**********" would be stored.
        if (masked := to_jsonable_python(secret)) and masked in text:
            msg = f"Can't store a {type(secret).__name__}: its value would be lost"
            raise TypeError(msg)
    return text


def _iter_secrets(data: Any) -> Iterator[Any]:
    match data:
        case Secret() | SecretStr() | SecretBytes():
            yield data
        case dict():
            for item in data.items():
                yield from _iter_secrets(item)
        case list() | tuple() | set() | frozenset():
            for item in data:
                yield from _iter_secrets(item)


def _serialize_value(value: Any, annotation: Any) -> Any:  # noqa: PLR0911
    """Serialize a Python value for SQLite storage."""
    if value is None:
        return None

    if _is_complex_type(annotation):
        if isinstance(value, BaseModel):
            return _dump_json(value, type(value))
        try:
            return json.dumps(value)
        except TypeError:  # an enum, a UUID, a list of models, ...
            return _dump_json(value, annotation)

    match value:
        case datetime():
            return value.isoformat()
        case date():
            return value.isoformat()
        case bool():
            return int(value)
        case bytes():
            return value
        case _:
            return value


def _deserialize_value(value: Any, annotation: Any) -> Any:  # noqa: PLR0911
    """Deserialize a SQLite value to Python."""
    if value is None:
        return None

    annotation = _unwrap_annotation(annotation)
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Handle Optional
    if origin in {Union, types.UnionType} and type(None) in args:
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            return _deserialize_value(value, non_none_args[0])

    # Handle datetime/date stored as TEXT (or JSON-quoted string from AwareDatetime)
    if annotation is datetime:
        if isinstance(value, str) and value.startswith('"'):
            value = json.loads(value)
        return datetime.fromisoformat(value)
    if annotation is date:
        if isinstance(value, str) and value.startswith('"'):
            value = json.loads(value)
        return date.fromisoformat(value)

    # Handle bool stored as INTEGER
    if annotation is bool:
        return bool(value)

    # Handle complex types stored as JSON
    if _is_complex_type(annotation):
        data = json.loads(value) if isinstance(value, str) else value
        # Check if it's a BaseModel subclass
        actual_type = annotation
        if origin in {Union, types.UnionType} and type(None) in args:
            non_none = [a for a in args if a is not type(None)]
            if non_none:
                actual_type = _unwrap_annotation(non_none[0])
        if isinstance(actual_type, type) and issubclass(actual_type, BaseModel):
            return actual_type.model_validate(data, by_name=True)
        return data

    return value


class ModelStore[T: BaseModel]:
    """Type-safe async SQLite storage for Pydantic models.

    Can be initialized with a model type, or opened from an existing database
    that has the schema stored.

    Example:
        ```python
        class User(BaseModel):
            name: str
            age: int
            email: str | None = None

        # Create new database with known type
        async with ModelStore(User, "users.db") as store:
            user_id = await store.insert(User(name="Alice", age=30))
            user = await store.get(user_id)
            all_users = await store.all()

        # Open existing database, reconstruct type from stored schema
        async with await ModelStore.open("users.db") as store:
            users = await store.all()  # Returns reconstructed model instances
        ```
    """

    def __init__(
        self,
        model_type: type[T] | None = None,
        path: str | Path = ":memory:",
        table_name: str | None = None,
    ) -> None:
        """Initialize the model store.

        Args:
            model_type: The Pydantic model class to store (required for new DBs)
            path: SQLite database path (":memory:" for in-memory)
            table_name: Custom table name (defaults to lowercase model name)

        Raises:
            ValueError: If model_type is None and path doesn't exist or is :memory:
        """
        self._path = str(path)
        self._connection: aiosqlite.Connection | None = None
        self._model_type: type[T] | None = model_type
        self._table_name = table_name
        self._columns: list[tuple[str, str, bool, Any]] | None = None
        self._pk_column: str = DEFAULT_PK_COLUMN
        self._import_path: str | None = None
        self._write_lock = asyncio.Lock()

        # Validate: can't create new DB without model_type
        if model_type is None:
            if self._path == ":memory:":
                msg = "model_type is required for in-memory databases"
                raise ValueError(msg)
            if not Path(self._path).exists():
                msg = f"model_type is required when database doesn't exist: {self._path}"
                raise ValueError(msg)
        else:
            self._table_name = table_name or model_type.__name__.lower()
            self._columns = self._build_column_definitions()
            field_names_lower = {name.lower() for name, _, _, _ in self._columns}
            self._pk_column = unique_name(DEFAULT_PK_COLUMN, field_names_lower)
            module = model_type.__module__
            if module != "__main__":
                self._import_path = f"{module}.{model_type.__name__}"

    @classmethod
    async def open(cls, path: str | Path, table_name: str | None = None) -> ModelStore[BaseModel]:
        """Open an existing database and reconstruct the model from stored schema.

        Args:
            path: Path to existing SQLite database
            table_name: Optional table name when a database stores multiple models

        Returns:
            ModelStore with reconstructed model type

        Raises:
            FileNotFoundError: If database doesn't exist
            ValueError: If database has no stored schema
        """
        path = Path(path)
        if not path.exists():
            msg = f"Database not found: {path}"
            raise FileNotFoundError(msg)

        return cls(model_type=None, path=path, table_name=table_name)  # ty: ignore[invalid-explicit-return]

    @property
    def model_type(self) -> type[T]:
        """The model class (original or reconstructed)."""
        if self._model_type is None:
            msg = "Model type not yet available. Use async context manager first."
            raise RuntimeError(msg)
        return self._model_type

    @property
    def json_schema(self) -> dict[str, Any]:
        """Get the JSON schema for the stored model."""
        return self.model_type.model_json_schema()

    @property
    def import_path(self) -> str | None:
        """Get the import path for the stored model, if available."""
        return self._import_path

    def _build_column_definitions(self) -> list[tuple[str, str, bool, Any]]:
        """Build column definitions from model fields.

        Returns:
            List of (name, sqlite_type, is_nullable, annotation) tuples
        """
        if self._model_type is None:
            msg = "Cannot build columns without model_type"
            raise RuntimeError(msg)

        columns: list[tuple[str, str, bool, Any]] = []
        for name, field_info in self._model_type.model_fields.items():
            annotation = field_info.annotation
            sqlite_type, is_nullable = _get_sqlite_type(annotation)
            # Fields with a default may still default to None
            if not field_info.is_required() and field_info.default is None:
                is_nullable = True
            columns.append((name, sqlite_type, is_nullable, annotation))
        return columns

    def _create_table_sql(self) -> str:
        """Generate CREATE TABLE SQL statement."""
        if self._columns is None:
            msg = "Columns not initialized"
            raise RuntimeError(msg)

        column_defs = [f"{_quote(self._pk_column)} INTEGER PRIMARY KEY AUTOINCREMENT"]
        for name, sqlite_type, is_nullable, _ in self._columns:
            null_clause = "" if is_nullable else " NOT NULL"
            column_defs.append(f"{_quote(name)} {sqlite_type}{null_clause}")
        columns_sql = ", ".join(column_defs)
        return f"CREATE TABLE IF NOT EXISTS {self._quoted_table} ({columns_sql})"

    async def _sync_table_schema(self, conn: aiosqlite.Connection) -> None:
        """Detect existing PK column and add missing columns with defaults to an existing table."""
        if self._columns is None or self._model_type is None:
            return
        cursor = await conn.execute(f"PRAGMA table_info({self._quoted_table})")
        table_info = list(await cursor.fetchall())
        if not table_info:
            return

        existing_cols = {row[1] for row in table_info}
        existing_cols_lower = {name.lower() for name in existing_cols}
        for row in table_info:
            if row[5] == 1:  # pk flag
                self._pk_column = row[1]
                break

        for name, sqlite_type, is_nullable, annotation in self._columns:
            if name in existing_cols or name.lower() in existing_cols_lower:
                continue
            field_info = self._model_type.model_fields[name]
            if field_info.is_required():
                msg = (
                    f"Table {self._table_name!r} is missing required column {name!r} "
                    f"and field has no default value"
                )
                raise ValueError(msg)
            default_val = field_info.get_default(call_default_factory=True)
            if default_val is PydanticUndefined:
                default_val = None
            serialized = _serialize_value(default_val, annotation)
            null_clause = "" if (is_nullable or serialized is None) else " NOT NULL"
            default_sql = _sql_literal(serialized)
            await conn.execute(
                f"ALTER TABLE {self._quoted_table} "
                f"ADD COLUMN {_quote(name)} {sqlite_type}{null_clause} DEFAULT {default_sql}"
            )

    def _create_meta_table_sql(self) -> str:
        """Generate CREATE TABLE SQL for metadata."""
        return f"""
            CREATE TABLE IF NOT EXISTS {META_TABLE} (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """

    async def _store_schema(self, conn: aiosqlite.Connection) -> None:
        """Store the model's JSON schema in the metadata table."""
        if self._model_type is None or self._table_name is None:
            return

        schema = self._model_type.model_json_schema(by_alias=False)
        model_name = self._model_type.__name__
        module = self._model_type.__module__
        import_path = f"{module}.{model_name}" if module != "__main__" else None
        schema_json = json.dumps(schema)

        entries: list[tuple[str, str]] = [
            ("schema", schema_json),
            ("model_name", model_name),
            ("table_name", self._table_name),
            (f"table:{self._table_name}:schema", schema_json),
            (f"table:{self._table_name}:model_name", model_name),
        ]
        if import_path:
            entries.append(("import_path", import_path))
            entries.append((f"table:{self._table_name}:import_path", import_path))

        for key, value in entries:
            await conn.execute(
                f"INSERT OR REPLACE INTO {META_TABLE} (key, value) VALUES (?, ?)",
                (key, value),
            )

    async def _load_schema(self, conn: aiosqlite.Connection) -> None:
        """Load and reconstruct model from stored schema."""
        import oxmodel

        from schemez.helpers import to_class_name

        # Check if meta table exists
        cursor = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (META_TABLE,),
        )
        if await cursor.fetchone() is None:
            msg = "Database has no metadata table. Cannot reconstruct model."
            raise ValueError(msg)

        cursor = await conn.execute(f"SELECT key, value FROM {META_TABLE}")
        meta = {row[0]: row[1] for row in await cursor.fetchall()}

        requested = self._table_name
        if requested is not None:
            prefix = f"table:{requested}:"
            if f"{prefix}schema" in meta:
                schema_raw = meta[f"{prefix}schema"]
                model_name = meta.get(f"{prefix}model_name", "DynamicModel")
                self._import_path = meta.get(f"{prefix}import_path")
            elif meta.get("table_name") == requested and "schema" in meta:
                schema_raw = meta["schema"]
                model_name = meta.get("model_name", "DynamicModel")
                self._import_path = meta.get("import_path")
            else:
                msg = f"No schema found for table {requested!r}"
                raise ValueError(msg)
        else:
            if "schema" not in meta:
                msg = "No schema found in database metadata"
                raise ValueError(msg)
            schema_raw = meta["schema"]
            model_name = meta.get("model_name", "DynamicModel")
            self._table_name = meta.get("table_name", model_name.lower())
            self._import_path = meta.get("import_path")

        schema = json.loads(schema_raw)

        # Reconstruct the model class and allow naive & aware datetimes
        model = oxmodel.load(schema, class_name=to_class_name(model_name))
        _replace_aware_datetime(model)
        self._model_type = cast("type[T]", model)
        self._columns = self._build_column_definitions()

        # Detect the existing table's primary key column (legacy `id` or `_rowid`)
        cursor = await conn.execute(f"PRAGMA table_info({self._quoted_table})")
        for row in await cursor.fetchall():
            if row[5] == 1:
                self._pk_column = row[1]
                break

    async def __aenter__(self) -> Self:
        """Open connection and create/load table."""
        import aiosqlite

        conn = await aiosqlite.connect(self._path)
        conn.row_factory = aiosqlite.Row
        try:
            if self._model_type is None:
                # Opening existing DB - reconstruct model from schema
                await self._load_schema(conn)
            else:
                # Creating new or opening with known type
                await conn.execute(self._create_meta_table_sql())
                await conn.execute(self._create_table_sql())
                await self._sync_table_schema(conn)
                await self._store_schema(conn)
                await conn.commit()
        except BaseException:
            # __aexit__ won't run; an open connection's worker thread blocks exit
            await conn.close()
            raise
        self._connection = conn
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Close connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None

    @property
    def _quoted_table(self) -> str:
        if self._table_name is None:
            msg = "Table name not initialized"
            raise RuntimeError(msg)
        return _quote(self._table_name)

    def _ensure_connected(self) -> aiosqlite.Connection:
        """Ensure we have an active connection."""
        if self._connection is None:
            msg = "ModelStore must be used as async context manager"
            raise RuntimeError(msg)
        return self._connection

    @asynccontextmanager
    async def _transaction(self) -> AsyncGenerator[aiosqlite.Connection]:
        """One write at a time: the connection has only one transaction for all tasks."""
        conn = self._ensure_connected()
        async with self._write_lock:
            try:
                yield conn
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    def _instance_to_row(self, instance: T) -> dict[str, Any]:
        """Convert model instance to row dict with serialized values."""
        if self._columns is None:
            msg = "Columns not initialized"
            raise RuntimeError(msg)

        row = {}
        for name, _, _, annotation in self._columns:
            value = getattr(instance, name)
            row[name] = _serialize_value(value, annotation)
        return row

    def _row_to_instance(self, row: aiosqlite.Row) -> T:
        """Convert database row to model instance."""
        if self._columns is None or self._model_type is None:
            msg = "Model not initialized"
            raise RuntimeError(msg)

        data = {}
        for name, _, _, annotation in self._columns:
            value = row[name]
            data[name] = _deserialize_value(value, annotation)
        return self._model_type.model_validate(data, by_name=True)  # the columns' names

    async def insert(self, instance: T) -> int:
        """Insert a model instance.

        A value in a field without a concrete type (`Any`) comes back as its JSON data, an
        enum member for example as its value.

        Args:
            instance: The model instance to insert

        Returns:
            The inserted row's id

        Raises:
            TypeError: If a field can't be stored, e.g. a `SecretStr`
        """
        async with self._transaction() as conn:
            return await self._insert_row(conn, instance)

    async def _insert_row(self, conn: aiosqlite.Connection, instance: T) -> int:
        row = self._instance_to_row(instance)
        columns = ", ".join(_quote(name) for name in row)
        placeholders = ", ".join("?" for _ in row)
        sql = f"INSERT INTO {self._quoted_table} ({columns}) VALUES ({placeholders})"
        cursor = await conn.execute(sql, list(row.values()))
        row_id = cursor.lastrowid
        assert row_id is not None  # always set after a successful INSERT
        return row_id

    async def insert_many(self, instances: Sequence[T]) -> list[int]:
        """Insert multiple model instances, all or none.

        Args:
            instances: The model instances to insert

        Returns:
            List of inserted row ids
        """
        async with self._transaction() as conn:
            return [await self._insert_row(conn, instance) for instance in instances]

    async def get(self, row_id: int) -> T | None:
        """Fetch a model instance by id.

        Args:
            row_id: The row id to fetch

        Returns:
            The model instance, or None if not found
        """
        conn = self._ensure_connected()
        sql = f"SELECT * FROM {self._quoted_table} WHERE {_quote(self._pk_column)} = ?"
        cursor = await conn.execute(sql, (row_id,))
        row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_instance(row)

    async def all(self) -> list[T]:
        """Fetch all model instances.

        Returns:
            List of all model instances
        """
        conn = self._ensure_connected()
        sql = f"SELECT * FROM {self._quoted_table}"
        cursor = await conn.execute(sql)
        rows = await cursor.fetchall()
        return [self._row_to_instance(row) for row in rows]

    async def delete(self, row_id: int) -> bool:
        """Delete a model instance by id.

        Args:
            row_id: The row id to delete

        Returns:
            True if a row was deleted, False otherwise
        """
        sql = f"DELETE FROM {self._quoted_table} WHERE {_quote(self._pk_column)} = ?"
        async with self._transaction() as conn:
            cursor = await conn.execute(sql, (row_id,))
            return cursor.rowcount > 0

    async def count(self) -> int:
        """Count total rows in the table.

        Returns:
            Number of rows
        """
        conn = self._ensure_connected()
        sql = f"SELECT COUNT(*) FROM {self._quoted_table}"
        cursor = await conn.execute(sql)
        row = await cursor.fetchone()
        return row[0] if row else 0

    async def query(self, **filters: Any) -> list[T]:
        """Query instances with simple equality filters.

        Args:
            **filters: Field-value pairs for WHERE clause (equality only)

        Returns:
            List of matching model instances

        Example:
            ```python
            users = await store.query(age=30, name="Alice")
            ```
        """
        conn = self._ensure_connected()

        if not filters:
            return await self.all()

        if self._columns is None:
            msg = "Columns not initialized"
            raise RuntimeError(msg)

        # Build WHERE clause
        conditions = []
        values = []
        annotations = {name: ann for name, _, _, ann in self._columns}

        for field, value in filters.items():
            if field not in annotations:
                msg = f"Unknown field: {field}"
                raise ValueError(msg)
            if value is None:
                conditions.append(f"{_quote(field)} IS NULL")
                continue
            conditions.append(f"{_quote(field)} = ?")
            values.append(_serialize_value(value, annotations[field]))

        where_clause = " AND ".join(conditions)
        sql = f"SELECT * FROM {self._quoted_table} WHERE {where_clause}"
        cursor = await conn.execute(sql, values)
        rows = await cursor.fetchall()
        return [self._row_to_instance(row) for row in rows]
