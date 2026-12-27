"""Tests for YAML with comments functionality."""

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, SecretStr, computed_field
import pytest
import yaml

from schemez.schema import Schema


if TYPE_CHECKING:
    from pathlib import Path


class DatabaseConfig(Schema):
    """Database configuration."""

    host: str = "localhost"
    """Database host address."""

    port: int = 5432
    """Database port number."""

    username: str
    """Database username for authentication."""

    password: str
    """Database password for authentication."""

    ssl_enabled: bool = False
    """Enable SSL/TLS connection to database."""


class ServerConfig(Schema):
    """Server configuration."""

    name: str
    """Server name identifier."""

    bind_address: str = "0.0.0.0"
    """IP address to bind the server to."""

    port: int = 8080
    """Port number for the server to listen on."""

    debug: bool = False
    """Enable debug mode with verbose logging."""

    database: DatabaseConfig
    """Database connection configuration."""

    allowed_origins: list[str] = Field(default_factory=list)
    """List of allowed CORS origins for web requests."""

    features: dict[str, bool] = Field(default_factory=dict)
    """Feature flags to enable/disable functionality."""


class ServiceType(Schema):
    """Service type configuration."""

    type: Literal["web", "api", "worker"]
    """Type of service to run."""

    replicas: int = 1
    """Number of service replicas to run."""


class ComplexConfig(Schema):
    """Complex nested configuration."""

    version: str = "1.0.0"
    """Configuration version number."""

    server: ServerConfig
    """Main server configuration."""

    services: list[ServiceType] = Field(default_factory=list)
    """List of services to configure."""

    metadata: dict[str, str] = Field(default_factory=dict)
    """Additional metadata for configuration."""


async def test_simple_yaml_with_comments():
    """Test basic YAML with comments for simple fields."""
    db_config = DatabaseConfig(
        host="db.example.com",
        port=3306,
        username="admin",
        password="secret123",
        ssl_enabled=True,
    )

    commented_yaml = db_config.model_dump_yaml(comments=True)

    # Check that all field comments are present
    assert "# Database host address" in commented_yaml
    assert "# Database port number" in commented_yaml
    assert "# Database username for authentication" in commented_yaml
    assert "# Database password for authentication" in commented_yaml
    assert "# Enable SSL/TLS connection to database" in commented_yaml

    # Check that values are preserved
    assert "host: db.example.com" in commented_yaml
    assert "port: 3306" in commented_yaml
    assert "username: admin" in commented_yaml
    assert "password: secret123" in commented_yaml
    assert "ssl_enabled: true" in commented_yaml

    print("=== Simple YAML with Comments ===")
    print(commented_yaml)


async def test_nested_yaml_with_comments():
    """Test YAML with comments for nested objects."""
    server_config = ServerConfig(
        name="main-server",
        bind_address="127.0.0.1",
        port=9000,
        debug=True,
        database=DatabaseConfig(
            host="nested-db.example.com",
            username="nested_user",
            password="nested_pass",
        ),
        allowed_origins=["https://app.com", "https://admin.com"],
        features={"auth": True, "logging": False},
    )

    commented_yaml = server_config.model_dump_yaml(comments=True)

    # Check top-level comments
    assert "# Server name identifier" in commented_yaml
    assert "# IP address to bind the server to" in commented_yaml
    assert "# Port number for the server to listen on" in commented_yaml
    assert "# Enable debug mode with verbose logging" in commented_yaml
    assert "# Database connection configuration" in commented_yaml
    assert "# List of allowed CORS origins for web requests" in commented_yaml
    assert "# Feature flags to enable/disable functionality" in commented_yaml

    # Check nested object comments
    assert "# Database host address" in commented_yaml
    assert "# Database username for authentication" in commented_yaml
    assert "# Database password for authentication" in commented_yaml

    # Check values are preserved
    assert "name: main-server" in commented_yaml
    assert "bind_address: 127.0.0.1" in commented_yaml
    assert "port: 9000" in commented_yaml
    assert "debug: true" in commented_yaml
    assert "host: nested-db.example.com" in commented_yaml
    assert "username: nested_user" in commented_yaml
    assert "- https://app.com" in commented_yaml
    assert "- https://admin.com" in commented_yaml
    assert "auth: true" in commented_yaml
    assert "logging: false" in commented_yaml

    print("\n=== Nested YAML with Comments ===")
    print(commented_yaml)


async def test_complex_nested_yaml_with_comments():
    """Test deeply nested structures with lists and dictionaries."""
    complex_config = ComplexConfig(
        version="2.1.0",
        server=ServerConfig(
            name="production-server",
            database=DatabaseConfig(
                host="prod-db.example.com",
                port=5432,
                username="prod_user",
                password="super_secure",
                ssl_enabled=True,
            ),
            allowed_origins=["https://prod.com"],
            features={"analytics": True, "beta_features": False},
        ),
        services=[
            ServiceType(type="web", replicas=3),
            ServiceType(type="api", replicas=2),
            ServiceType(type="worker", replicas=1),
        ],
        metadata={"environment": "production", "region": "us-east-1"},
    )

    commented_yaml = complex_config.model_dump_yaml(comments=True)

    # Check root level comments
    assert "# Configuration version number" in commented_yaml
    assert "# Main server configuration" in commented_yaml
    assert "# List of services to configure" in commented_yaml
    assert "# Additional metadata for configuration" in commented_yaml

    # Check nested server comments
    assert "# Server name identifier" in commented_yaml
    assert "# Database connection configuration" in commented_yaml

    # Check deeply nested database comments
    assert "# Database host address" in commented_yaml
    assert "# Database port number" in commented_yaml
    assert "# Enable SSL/TLS connection to database" in commented_yaml

    # Array items don't currently get individual field comments
    # This is a known limitation - only the array itself gets a comment
    # Individual object fields within arrays are not yet supported

    # Verify structure is preserved
    assert "version: 2.1.0" in commented_yaml
    assert "name: production-server" in commented_yaml
    assert "host: prod-db.example.com" in commented_yaml
    assert "type: web" in commented_yaml
    assert "replicas: 3" in commented_yaml
    assert "type: api" in commented_yaml
    assert "replicas: 2" in commented_yaml
    assert "environment: production" in commented_yaml
    assert "region: us-east-1" in commented_yaml

    print("\n=== Complex Nested YAML with Comments ===")
    print(commented_yaml)


async def test_empty_collections_with_comments():
    """Test that empty collections still get comments."""
    server_config = ServerConfig(
        name="empty-test",
        database=DatabaseConfig(username="user", password="pass"),
        # allowed_origins and features will be empty
    )

    commented_yaml = server_config.model_dump_yaml(comments=True)

    # Empty collections should still have comments
    assert "# List of allowed CORS origins for web requests" in commented_yaml
    assert "# Feature flags to enable/disable functionality" in commented_yaml

    # Check structure
    assert "allowed_origins: []" in commented_yaml or "allowed_origins:" in commented_yaml
    assert "features: {}" in commented_yaml or "features:" in commented_yaml

    print("\n=== Empty Collections with Comments ===")
    print(commented_yaml)


async def test_multiline_description_truncation():
    """Test that multiline descriptions are truncated to first line."""

    class MultilineDescConfig(Schema):
        """Config with multiline descriptions."""

        field_with_long_desc: str
        """This is a very long description that spans multiple lines.

        It has additional details on the second line.
        And even more information on the third line.
        This should be truncated to just the first line.
        """

        normal_field: int = 42
        """Short description."""

    config = MultilineDescConfig(field_with_long_desc="test")
    commented_yaml = config.model_dump_yaml(comments=True)

    # Should only show first line
    assert "# This is a very long description that spans multiple lines" in commented_yaml
    assert "additional details" not in commented_yaml
    assert "# Short description" in commented_yaml

    print("\n=== Multiline Description Truncation ===")
    print(commented_yaml)


async def test_yaml_without_comments_comparison():
    """Test that regular YAML output doesn't have comments."""
    db_config = DatabaseConfig(host="test.db", username="test_user", password="test_pass")

    regular_yaml = db_config.model_dump_yaml()
    commented_yaml = db_config.model_dump_yaml(comments=True)

    # Regular YAML should not have comments
    assert "#" not in regular_yaml

    # Commented YAML should have comments
    assert "#" in commented_yaml
    assert "# Database host address" in commented_yaml

    print("\n=== Regular YAML (no comments) ===")
    print(regular_yaml)
    print("\n=== Same config with comments ===")
    print(commented_yaml)


def test_validate_uses_the_validated_instance():
    """With validate=True the dump comes from the validated model (validators applied)."""
    from pydantic import field_validator

    from schemez.commented_yaml import create_yaml_description

    class Shouting(Schema):
        word: str

        @field_validator("word")
        @classmethod
        def _upper(cls, value: str) -> str:
            return value.upper()

    validated = create_yaml_description(Shouting, validate=True)
    constructed = create_yaml_description(Shouting)
    assert validated == constructed.upper().replace("WORD:", "word:")
    assert validated != constructed


class Note(Schema):
    """A model with values that go over several lines."""

    note: str
    """A note."""

    notes: list[str] = Field(default_factory=list)
    """More notes."""


class Notebook(Note):
    """A model with nested notes."""

    children: list[Note] = Field(default_factory=list)
    """Child notes."""

    child: Note | None = None
    """One child note."""

    last: int = 1
    """The last field."""


TEXTS = [
    "word " * 40 + "end",
    "a: b\nc: d\n",
    "a: b\nnote: d",
    "# x " * 30,
    "it's: long " * 20,
    "ends with '\nlast: 5",
    'quotes " and \\ ' * 20,
    "\n\n",
    "ünicode\u2028last: 5",
    "- item\n- item",
    "short",
]


@pytest.mark.parametrize("text", TEXTS, ids=range(len(TEXTS)))
@pytest.mark.parametrize("default_flow_style", [None, False, True])
def test_comments_do_not_change_values(text: str, default_flow_style: bool | None) -> None:
    leaf = Note(note=text, notes=[text, "short"])
    instance = Notebook(note=text, notes=[text, text], last=5, children=[leaf, leaf], child=leaf)
    commented = instance.model_dump_yaml(
        comments=True, sort_keys=False, default_flow_style=default_flow_style
    )
    assert Notebook.from_yaml(commented) == instance
    if not default_flow_style:
        assert "\nlast: 5  # The last field.\n" in commented


def test_comment_of_a_long_value_is_above_it() -> None:
    child = Note(note="word " * 40)
    lines = Notebook(note="short", child=child).model_dump_yaml(comments=True).split("\n")
    (above,) = [i for i, line in enumerate(lines) if line == "  # A note."]
    assert lines[above + 1].startswith("  note: 'word word")
    assert "note: short  # A note." in lines


def test_saved_none_is_not_replaced_by_the_default(tmp_path: Path) -> None:
    class Limits(Schema):
        timeout: int | None = 30
        retries: int | None
        note: str | None = None

    class Config(Schema):
        limits: Limits

    config = Config(limits=Limits(timeout=None, retries=None))
    path = tmp_path / "config.yaml"
    config.save(path)
    assert Config.from_yaml(path.read_text("utf-8")) == config


def test_saved_file_has_no_null_for_a_default_of_none(tmp_path: Path) -> None:
    """Such a line says nothing, and doesn't load if the annotation is without None."""

    class Item(BaseModel):
        name: str = None  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
        size: int | None = Field(default=1, alias="itemSize")

        model_config = ConfigDict(serialize_by_alias=True)

    class Config(Schema):
        note: str = None  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
        item: Item = Field(default_factory=Item)
        items: list[Item]
        by_name: dict[str, Item | None]
        pair: tuple[int | None, Item]

    item = Item(itemSize=None)
    config = Config(items=[item], by_name={"a": item, "b": None}, pair=(None, item))
    path = tmp_path / "config.yaml"
    config.save(path)
    text = path.read_text("utf-8")
    assert "note" not in text
    assert "name:" not in text.replace("by_name:", "")
    loaded = Config.from_yaml(text)
    assert loaded.by_name == {"a": item, "b": None}
    assert loaded.items == [item]
    assert loaded.pair == (None, item)


def test_secrets_omitted_by_default_and_plain_when_included(tmp_path: Path) -> None:
    class Provider(Schema):
        api_key: SecretStr | None = None

    class App(Schema):
        name: str = "demo"
        provider: Provider = Provider()

    app = App(provider=Provider(api_key=SecretStr("REAL-KEY")))
    for mode in ("python", "json"):
        dumped = app.model_dump_yaml(mode=mode)
        assert "REAL-KEY" not in dumped
        assert "**********" not in dumped
        assert yaml.safe_load(dumped) == {"name": "demo", "provider": {}}

    dumped_with_secrets = app.model_dump_yaml(include_secrets=True)
    assert yaml.safe_load(dumped_with_secrets) == {
        "name": "demo",
        "provider": {"api_key": "REAL-KEY"},
    }
    assert App.from_yaml(dumped_with_secrets) == app

    path = tmp_path / "app.yml"
    app.save(path)
    assert "REAL-KEY" not in path.read_text("utf-8")
    assert yaml.safe_load(path.read_text("utf-8")) == {"name": "demo", "provider": {}}


@pytest.mark.parametrize("mode", ["python", "json"])
def test_secrets_in_any_container_are_omitted_or_plain(mode: Literal["python", "json"]) -> None:
    secret = SecretStr("REAL-KEY")

    class Provider(Schema):
        api_key: SecretStr | None = Field(default=None, alias="apiKey")

    @dataclass
    class Login:
        password: SecretStr | None = None
        user: str = "me"

    class App(Schema):
        model_config = ConfigDict(extra="allow")

        by_id: dict[int, SecretStr] = Field(default={})
        providers: dict[int, Provider] = Field(default={})
        login: Login = Field(default_factory=Login)
        unique: set[SecretStr] = Field(default=set())
        queue: deque[SecretStr] = Field(default_factory=deque)

    app = App(
        by_id={1: secret},
        providers={2: Provider(apiKey=secret)},
        login=Login(password=secret),
        unique={secret},
        queue=deque([secret]),
        extra={"keys": [secret]},  # ty: ignore[unknown-argument]
    )
    text = app.model_dump_yaml(mode=mode)
    assert "REAL-KEY" not in text
    assert "***" not in text

    plain = yaml.safe_load(app.model_dump_yaml(mode=mode, include_secrets=True))
    assert list(plain["by_id"].values()) == ["REAL-KEY"]
    assert list(plain["providers"].values()) == [{"apiKey": "REAL-KEY"}]
    assert plain["login"] == {"password": "REAL-KEY", "user": "me"}
    assert list(plain["unique"]) == plain["queue"] == ["REAL-KEY"]
    assert plain["extra"] == {"keys": ["REAL-KEY"]}


def test_computed_secrets_are_omitted() -> None:
    class App(Schema):
        name: str = "demo"

        @computed_field
        @property
        def tokens(self) -> list[SecretStr]:
            return [SecretStr("REAL-KEY")]

    for mode in ("python", "json"):
        assert yaml.safe_load(App().model_dump_yaml(mode=mode)) == {"name": "demo"}


def test_sequences_with_omitted_secrets_are_not_shortened(tmp_path: Path) -> None:
    class Token(RootModel[SecretStr]):
        pass

    class App(Schema):
        login: tuple[str, SecretStr] = ("me", SecretStr(""))
        names: list[str] = Field(default=[])
        keys: list[SecretStr] = Field(default=[])
        token: Token = Token(SecretStr(""))

    secret = SecretStr("REAL-KEY")
    app = App(login=("you", secret), names=["a"], keys=[secret], token=Token(secret))
    app.save(tmp_path / "app.yml")
    text = (tmp_path / "app.yml").read_text("utf-8")
    assert yaml.safe_load(text) == {"names": ["a"]}
    assert App.from_yaml(text) == App(names=["a"])
    assert App.from_yaml(app.model_dump_yaml(include_secrets=True)) == app


def test_aliased_schema_roundtrips_yaml_and_keeps_comments(tmp_path: Path) -> None:
    class Config(Schema):
        user_name: str = Field(default="nobody", alias="userName", description="Who it is")
        port: int = 1

    config = Config.from_yaml("userName: phil")
    commented = config.model_dump_yaml(comments=True)
    assert "userName: phil  # Who it is" in commented
    assert Config.from_yaml(commented) == config

    path = tmp_path / "config.yaml"
    config.save(path)
    assert Config.from_yaml(path.read_text("utf-8")) == config
    # Legacy files written with field names remain loadable
    assert Config.from_yaml("user_name: phil\nport: 2\n") == Config(userName="phil", port=2)
