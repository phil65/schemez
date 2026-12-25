"""Tests for ModelStore."""

import asyncio
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
import json
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    Secret,
    SecretBytes,
    SecretStr,
    create_model,
    field_serializer,
)
import pytest

from schemez.storage import ModelStore


class SimpleModel(BaseModel):
    name: str
    age: int


class ComplexModel(BaseModel):
    name: str
    score: float
    active: bool
    email: str | None = None
    tags: list[str] = []
    metadata: dict[str, int] = {}


class NestedModel(BaseModel):
    title: str
    inner: SimpleModel


class DateTimeModel(BaseModel):
    name: str
    created_at: datetime
    birth_date: date


async def test_insert_and_get():
    async with ModelStore(SimpleModel) as store:
        user = SimpleModel(name="Alice", age=30)
        row_id = await store.insert(user)
        assert row_id == 1

        retrieved = await store.get(row_id)
        assert retrieved is not None
        assert retrieved.name == "Alice"
        assert retrieved.age == 30  # noqa: PLR2004


async def test_get_nonexistent():
    async with ModelStore(SimpleModel) as store:
        result = await store.get(999)
        assert result is None


async def test_insert_many():
    async with ModelStore(SimpleModel) as store:
        users = [
            SimpleModel(name="Alice", age=30),
            SimpleModel(name="Bob", age=25),
            SimpleModel(name="Charlie", age=35),
        ]
        ids = await store.insert_many(users)
        assert ids == [1, 2, 3]

        all_users = await store.all()
        assert len(all_users) == 3  # noqa: PLR2004


async def test_delete():
    async with ModelStore(SimpleModel) as store:
        user = SimpleModel(name="Alice", age=30)
        row_id = await store.insert(user)

        deleted = await store.delete(row_id)
        assert deleted is True

        retrieved = await store.get(row_id)
        assert retrieved is None


async def test_delete_nonexistent():
    async with ModelStore(SimpleModel) as store:
        deleted = await store.delete(999)
        assert deleted is False


async def test_count():
    async with ModelStore(SimpleModel) as store:
        assert await store.count() == 0

        await store.insert(SimpleModel(name="Alice", age=30))
        assert await store.count() == 1

        await store.insert(SimpleModel(name="Bob", age=25))
        assert await store.count() == 2  # noqa: PLR2004


async def test_query():
    async with ModelStore(SimpleModel) as store:
        await store.insert_many([
            SimpleModel(name="Alice", age=30),
            SimpleModel(name="Bob", age=30),
            SimpleModel(name="Charlie", age=25),
        ])

        results = await store.query(age=30)
        assert len(results) == 2  # noqa: PLR2004
        assert all(u.age == 30 for u in results)  # noqa: PLR2004

        results = await store.query(name="Alice", age=30)
        assert len(results) == 1
        assert results[0].name == "Alice"


async def test_query_empty_filters():
    async with ModelStore(SimpleModel) as store:
        await store.insert(SimpleModel(name="Alice", age=30))
        results = await store.query()
        assert len(results) == 1


async def test_query_unknown_field():
    async with ModelStore(SimpleModel) as store:
        with pytest.raises(ValueError, match="Unknown field"):
            await store.query(nonexistent=42)


async def test_complex_types():
    async with ModelStore(ComplexModel) as store:
        model = ComplexModel(
            name="Test",
            score=3.14,
            active=True,
            email="test@example.com",
            tags=["a", "b", "c"],
            metadata={"x": 1, "y": 2},
        )
        row_id = await store.insert(model)

        retrieved = await store.get(row_id)
        assert retrieved is not None
        assert retrieved.name == "Test"
        assert retrieved.score == pytest.approx(3.14)
        assert retrieved.active is True
        assert retrieved.email == "test@example.com"
        assert retrieved.tags == ["a", "b", "c"]
        assert retrieved.metadata == {"x": 1, "y": 2}


async def test_optional_none():
    async with ModelStore(ComplexModel) as store:
        model = ComplexModel(name="Test", score=1.0, active=False)
        row_id = await store.insert(model)

        retrieved = await store.get(row_id)
        assert retrieved is not None
        assert retrieved.email is None


async def test_nested_model():
    async with ModelStore(NestedModel) as store:
        model = NestedModel(
            title="Outer",
            inner=SimpleModel(name="Inner", age=10),
        )
        row_id = await store.insert(model)

        retrieved = await store.get(row_id)
        assert retrieved is not None
        assert retrieved.title == "Outer"
        assert isinstance(retrieved.inner, SimpleModel)
        assert retrieved.inner.name == "Inner"
        assert retrieved.inner.age == 10  # noqa: PLR2004


async def test_datetime_handling():
    async with ModelStore(DateTimeModel) as store:
        now = datetime(2024, 1, 15, 10, 30, 0)
        today = date(2024, 1, 15)
        model = DateTimeModel(name="Test", created_at=now, birth_date=today)

        row_id = await store.insert(model)
        retrieved = await store.get(row_id)

        assert retrieved is not None
        assert retrieved.created_at == now
        assert retrieved.birth_date == today


async def test_custom_table_name():
    async with ModelStore(SimpleModel, table_name="custom_users") as store:
        assert store._table_name == "custom_users"
        await store.insert(SimpleModel(name="Alice", age=30))
        assert await store.count() == 1


async def test_context_manager_required():
    store = ModelStore(SimpleModel)
    with pytest.raises(RuntimeError, match="must be used as async context manager"):
        await store.insert(SimpleModel(name="Alice", age=30))


async def test_all_empty():
    async with ModelStore(SimpleModel) as store:
        results = await store.all()
        assert results == []


async def test_schema_storage_and_reconstruction(tmp_path):
    """Test that schema is stored and model can be reconstructed."""
    db_path = tmp_path / "test.db"

    # Create and populate database
    async with ModelStore(SimpleModel, db_path) as store:
        await store.insert(SimpleModel(name="Alice", age=30))
        await store.insert(SimpleModel(name="Bob", age=25))

    # Reopen without providing model type
    async with await ModelStore.open(db_path) as store:
        # Model type should be reconstructed
        assert store.model_type is not None
        assert store.model_type.__name__ == "SimpleModel"

        # Should be able to query
        all_items = await store.all()
        assert len(all_items) == 2  # noqa: PLR2004
        assert all_items[0].name == "Alice"
        assert all_items[0].age == 30  # noqa: PLR2004


async def test_schema_reconstruction_complex_model(tmp_path):
    """Test reconstruction of model with complex types."""
    db_path = tmp_path / "complex.db"

    async with ModelStore(ComplexModel, db_path) as store:
        await store.insert(
            ComplexModel(
                name="Test",
                score=3.14,
                active=True,
                tags=["a", "b"],
                metadata={"x": 1},
            )
        )

    async with await ModelStore.open(db_path) as store:
        items = await store.all()
        assert len(items) == 1
        assert items[0].name == "Test"
        assert items[0].score == pytest.approx(3.14)
        assert items[0].active is True
        assert items[0].tags == ["a", "b"]
        assert items[0].metadata == {"x": 1}


async def test_open_nonexistent_database():
    """Test that opening nonexistent database raises error."""
    with pytest.raises(FileNotFoundError, match="Database not found"):
        await ModelStore.open("/nonexistent/path.db")


async def test_model_type_required_for_memory():
    """Test that model_type is required for in-memory databases."""
    with pytest.raises(ValueError, match="model_type is required for in-memory"):
        ModelStore(model_type=None, path=":memory:")


async def test_model_type_required_for_new_file(tmp_path):
    """Test that model_type is required when creating new database."""
    db_path = tmp_path / "new.db"
    with pytest.raises(ValueError, match="model_type is required when database doesn't exist"):
        ModelStore(model_type=None, path=db_path)


async def test_json_schema_property():
    """Test that json_schema property returns the model's schema."""
    async with ModelStore(SimpleModel) as store:
        schema = store.json_schema
        assert schema["type"] == "object"
        assert "name" in schema["properties"]
        assert "age" in schema["properties"]


async def test_model_type_property_before_enter():
    """Test that model_type works before entering context when provided."""
    store = ModelStore(SimpleModel)
    # Before entering, model_type should still work since it was provided
    assert store.model_type == SimpleModel


class KeywordModel(BaseModel):
    order: int
    group: str
    note: str | None = None


async def test_sql_keyword_identifiers(tmp_path):
    path = tmp_path / "kw.db"
    async with ModelStore(KeywordModel, path=path, table_name="select") as store:
        await store.insert(KeywordModel(order=1, group="a"))
        await store.insert_many([KeywordModel(order=2, group="b", note="x")])
        assert [m.order for m in await store.query(group="b")] == [2]
        assert await store.count() == 2  # noqa: PLR2004


async def test_query_none_matches_null():
    async with ModelStore(KeywordModel) as store:
        await store.insert(KeywordModel(order=1, group="a"))
        await store.insert(KeywordModel(order=2, group="b", note="x"))
        assert [m.order for m in await store.query(note=None)] == [1]


async def test_required_columns_are_not_null():
    async with ModelStore(KeywordModel) as store:
        conn = store._ensure_connected()
        cursor = await conn.execute('PRAGMA table_info("keywordmodel")')
        notnull = {row[1]: bool(row[3]) for row in await cursor.fetchall()}
        assert notnull["order"] is True
        assert notnull["note"] is False


async def test_failed_enter_closes_connection(monkeypatch):
    store = ModelStore(SimpleModel)

    async def boom(conn):
        raise RuntimeError("schema store failed")

    monkeypatch.setattr(store, "_store_schema", boom)
    with pytest.raises(RuntimeError, match="schema store failed"):
        await store.__aenter__()
    assert store._connection is None


async def test_reopened_model_keeps_its_name(tmp_path):
    """The name of the model is stored, its title may be another one."""
    pytest.importorskip("oxmodel")

    class UserRecord(BaseModel):
        model_config = ConfigDict(title="User schema v2")
        name: str

    path = tmp_path / "users.db"
    async with ModelStore(UserRecord, path) as store:
        await store.insert(UserRecord(name="Alice"))
    async with await ModelStore.open(path) as store:
        assert store._model_type.__name__ == "UserRecord"
        assert [u.model_dump() for u in await store.all()] == [{"name": "Alice"}]


class Color(Enum):
    RED = "red"


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (Color, Color.RED),
        (Color | None, Color.RED),
        (UUID, UUID(int=1)),
        (Decimal, Decimal("1.50")),
        (Path, Path("a/b")),
        (set[int], {1}),
        (list[SimpleModel], [SimpleModel(name="Alice", age=30)]),
        (dict[str, SimpleModel], {"a": SimpleModel(name="Alice", age=30)}),
        (dict[Color, int], {Color.RED: 1}),
        (list[datetime], [datetime(2026, 1, 2, 3, 4)]),
        (list[float], [1.5, float("inf")]),
        (tuple[int, str], (1, "a")),
    ],
)
async def test_types_json_does_not_know(annotation: Any, value: Any) -> None:
    model = create_model("Item", value=(annotation, ...))
    async with ModelStore(model) as store:
        item = model(value=value)
        assert await store.get(await store.insert(item)) == item
        assert await store.query(value=value) == [item]


class Login(BaseModel):
    user: str
    password: SecretStr


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (SecretStr, SecretStr("pw")),
        (SecretBytes | None, SecretBytes(b"pw")),
        (Secret[int], Secret[int](1)),
        (dict[str, list[SecretStr]], {"a": [SecretStr("pw")]}),
        (list[Login], [Login(user="x", password=SecretStr("pw"))]),
        (Any, SecretStr("pw")),
    ],
)
async def test_secrets_are_refused(annotation: Any, value: Any) -> None:
    """Pydantic writes them as "**********": the value would be lost without a message."""
    model = create_model("Item", value=(annotation, ...))
    async with ModelStore(model) as store:
        with pytest.raises(TypeError, match="Can't store a Secret"):
            await store.insert(model(value=value))
        assert await store.count() == 0


async def test_secrets_with_a_serializer_of_their_own() -> None:
    class Account(Login):
        @field_serializer("password", when_used="json")
        def _dump_password(self, value: SecretStr) -> str:
            return value.get_secret_value()

    model = create_model("Item", value=(list[Account], ...))
    async with ModelStore(model) as store:
        item = model(value=[Account(user="x", password=SecretStr("pw"))])
        assert await store.get(await store.insert(item)) == item


async def test_stored_text_of_json_types_is_unchanged() -> None:
    """Filters compare the text: rows of earlier versions are still found."""
    value = {"b": [1, 2], "a": ["ü"]}
    model = create_model("Item", value=(dict[str, list[Any]], ...))
    async with ModelStore(model) as store:
        await store.insert(model(value=value))
        cursor = await store._ensure_connected().execute("SELECT value FROM item")
        assert [row[0] for row in await cursor.fetchall()] == [json.dumps(value)]


async def test_fields_with_alias() -> None:
    class Address(BaseModel):
        zip_code: str = Field(alias="zipCode")

    class User(BaseModel):
        user_name: str = Field(alias="userName")
        nick: str | None = Field(default=None, validation_alias="nickName")
        home: Address
        others: list[Address] = []

    address = {"zipCode": "12345"}
    data = {"userName": "x", "nickName": "y", "home": address, "others": [address]}
    user = User.model_validate(data)
    async with ModelStore(User) as store:
        assert await store.get(await store.insert(user)) == user
        assert await store.query(user_name="x") == [user]


async def test_writes_do_not_mix_with_a_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A write during insert_many waits: the batch stays atomic, and the write is kept."""
    async with ModelStore(SimpleModel) as store:
        first = await store.insert(SimpleModel(name="first", age=0))
        insert_row = store._insert_row
        in_batch = asyncio.Event()
        resume = asyncio.Event()

        async def insert_row_slowly(conn: Any, instance: Any) -> int:
            if instance.name == "bad":
                in_batch.set()
                await resume.wait()
                raise RuntimeError(instance.name)
            return await insert_row(conn, instance)

        monkeypatch.setattr(store, "_insert_row", insert_row_slowly)
        names = ["batch", "bad"]
        batch = asyncio.create_task(
            store.insert_many([SimpleModel(name=name, age=1) for name in names])
        )
        await in_batch.wait()
        insert = asyncio.create_task(store.insert(SimpleModel(name="single", age=2)))
        delete = asyncio.create_task(store.delete(first))
        # Both wait for the lock, for as long as the batch isn't finished
        done, _ = await asyncio.wait([insert, delete], timeout=0.05)
        resume.set()
        with pytest.raises(RuntimeError, match="bad"):
            await batch
        assert not done
        await insert
        assert await delete
        assert [user.name for user in await store.all()] == ["single"]


async def test_failed_insert_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    async with ModelStore(SimpleModel) as store:
        conn = store._ensure_connected()
        commit = conn.commit

        async def failing_commit() -> None:
            raise RuntimeError("commit")

        monkeypatch.setattr(conn, "commit", failing_commit)
        with pytest.raises(RuntimeError, match="commit"):
            await store.insert(SimpleModel(name="lost", age=1))
        monkeypatch.setattr(conn, "commit", commit)
        await store.insert(SimpleModel(name="kept", age=1))
        assert [user.name for user in await store.all()] == ["kept"]


async def test_model_with_id_field_and_legacy_id_pk_compat(tmp_path: Path) -> None:
    import aiosqlite

    class UserWithId(BaseModel):
        id: int
        name: str

    class UpperId(BaseModel):
        ID: str
        name: str

    async with ModelStore(UserWithId) as store:
        row_id = await store.insert(UserWithId(id=42, name="Alice"))
        assert await store.get(row_id) == UserWithId(id=42, name="Alice")
        assert await store.query(id=42) == [UserWithId(id=42, name="Alice")]
        assert await store.delete(row_id) is True

    async with ModelStore(UpperId) as store:
        row_id = await store.insert(UpperId(ID="abc", name="Bob"))
        assert await store.get(row_id) == UpperId(ID="abc", name="Bob")

    # Legacy DB created with `id INTEGER PRIMARY KEY AUTOINCREMENT` still works
    legacy_db = tmp_path / "legacy.db"
    async with aiosqlite.connect(legacy_db) as conn:
        await conn.execute(
            'CREATE TABLE "simplemodel" '
            '(id INTEGER PRIMARY KEY AUTOINCREMENT, "name" TEXT NOT NULL, "age" INTEGER NOT NULL)'
        )
        await conn.execute('INSERT INTO "simplemodel" ("name", "age") VALUES (?, ?)', ("Old", 50))
        await conn.commit()

    async with ModelStore(SimpleModel, legacy_db) as store:
        assert await store.get(1) == SimpleModel(name="Old", age=50)
        assert await store.delete(1) is True
        assert await store.count() == 0


async def test_open_reads_datetime_aware_datetime_and_aliased_models(tmp_path: Path) -> None:
    pytest.importorskip("oxmodel")

    class Event(BaseModel):
        at: datetime

    class AwareEvent(BaseModel):
        at: AwareDatetime

    class AliasedUser(BaseModel):
        user_name: str = Field(alias="userName")

    class Team(BaseModel):
        lead: AliasedUser

    user = AliasedUser(userName="phil")
    cases: list[tuple[BaseModel, dict[str, Any]]] = [
        (Event(at=datetime(2026, 1, 1, tzinfo=UTC)), {"at": datetime(2026, 1, 1, tzinfo=UTC)}),
        (Event(at=datetime(2026, 1, 1, 12, 0)), {"at": datetime(2026, 1, 1, 12, 0)}),
        (
            AwareEvent(at=datetime(2026, 1, 1, tzinfo=UTC)),
            {"at": datetime(2026, 1, 1, tzinfo=UTC)},
        ),
        (user, {"user_name": "phil"}),
        (Team(lead=user), {"lead": {"user_name": "phil"}}),
    ]
    for i, (item, expected) in enumerate(cases):
        path = tmp_path / f"case_{i}.db"
        async with ModelStore(type(item), path) as store:
            await store.insert(item)
        async with await ModelStore.open(path) as store:
            rows = await store.all()
            assert [r.model_dump() for r in rows] == [expected]


async def test_nested_model_with_secret_is_refused() -> None:
    class Account(BaseModel):
        login: Login

    async with ModelStore(Account) as store:
        with pytest.raises(TypeError, match="Can't store a SecretStr"):
            await store.insert(Account(login=Login(user="alice", password=SecretStr("secret"))))
        assert await store.count() == 0


type _MaybeInt = int | None


async def test_schema_migration_multiple_tables_and_any_alias_nullability(tmp_path: Path) -> None:
    pytest.importorskip("oxmodel")

    old_note = create_model("Note", title=str)
    new_note = create_model("Note", title=str, tag=(str, "none"))
    req_note = create_model("Note", title=str, tag=(str, ...))
    other = create_model("Other", n=int)
    loose = create_model("Loose", data=Any, maybe=_MaybeInt)

    path = tmp_path / "notes.db"
    async with ModelStore(old_note, path) as store:
        await store.insert(old_note(title="a"))
    async with ModelStore(other, path) as store:
        await store.insert(other(n=7))

    # Earlier table remains accessible via table_name
    async with await ModelStore.open(path, table_name="note") as store:
        assert store.model_type.__name__ == "Note"
        assert [r.model_dump() for r in await store.all()] == [{"title": "a"}]

    # Adding a required column raises before overwriting the stored schema
    with pytest.raises(ValueError, match="missing required column 'tag'"):
        async with ModelStore(req_note, path):
            pass
    async with await ModelStore.open(path, table_name="note") as store:
        assert [r.model_dump() for r in await store.all()] == [{"title": "a"}]

    # Adding a column with a default migrates the existing table cleanly
    async with ModelStore(new_note, path) as store:
        assert [r.model_dump() for r in await store.all()] == [{"title": "a", "tag": "none"}]
        await store.insert(new_note(title="b", tag="work"))
    async with await ModelStore.open(path, table_name="note") as store:
        assert [r.model_dump() for r in await store.all()] == [
            {"title": "a", "tag": "none"},
            {"title": "b", "tag": "work"},
        ]

    # None in Any and TypeAliasType of X | None
    async with ModelStore(loose) as store:
        rid = await store.insert(loose(data=None, maybe=None))
        assert (await store.get(rid)).model_dump() == {"data": None, "maybe": None}
