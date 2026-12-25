"""Writing models to YAML and reading them back, with plain YAML types only."""

from collections import deque
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from ipaddress import IPv4Address
import json
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import (
    ByteSize,
    HttpUrl,
    ImportString,
    Secret,
    SecretBytes,
    SecretStr,
    ValidationError,
    create_model,
)
import pytest
import yamling

from schemez import Schema, YAMLCode
from schemez.commented_yaml import create_yaml_description


class Color(Enum):
    RED = "red"


class Pair(Enum):
    ONE = (1, "a")


class Level(IntEnum):
    LOW = 1


class Mode(StrEnum):
    FAST = "fast"


CASES: list[tuple[Any, Any]] = [
    (Color, Color.RED),
    (Level, Level.LOW),
    (Mode, Mode.FAST),
    (Literal[Mode.FAST], Mode.FAST),
    (tuple[int, str], (1, "a")),
    (tuple[tuple[int, ...], ...], ((1, 2), (3,))),
    (Path, Path("some/dir")),
    (list[Path], [Path("a"), Path("b")]),
    (dict[str, tuple[Color, Path]], {"x": (Color.RED, Path("a"))}),
    (dict[Color, int], {Color.RED: 1}),
    (list[ImportString], [Decimal, Color, json.dumps]),
    (dict[int, str], {1: "a"}),
    (set[Color], {Color.RED}),
    (set[tuple[int, int]], {(1, 2)}),
    (frozenset[int], frozenset({1, 2})),
    (deque[int], deque([1, 2])),
    (UUID, UUID(int=5)),
    (Decimal, Decimal("1.10")),
    (IPv4Address, IPv4Address("127.0.0.1")),
    (HttpUrl, HttpUrl("http://example.com/")),
    (datetime, datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)),
    (date, date(2026, 1, 2)),
    (time, time(1, 2)),
    (timedelta, timedelta(hours=1)),
    (bytes, b"\xff\x00"),
    (float, float("inf")),
    (ByteSize, ByteSize(3)),
    (SecretStr, SecretStr("hush")),
    (SecretBytes, SecretBytes(b"hush")),
    (Secret[date], Secret[date](date(2026, 1, 2))),
    (str, "!!python/name:os.system"),
]


@pytest.mark.parametrize(("annotation", "value"), CASES, ids=lambda x: str(x)[:30])
def test_values_come_back(annotation: Any, value: Any, tmp_path: Path) -> None:
    model = create_model("Config", __base__=Schema, x=(annotation, ...))
    instance = model(x=value)
    text = instance.model_dump_yaml(include_secrets=True)
    assert yamling.load_yaml(text, mode="safe")  # nothing only Python can read
    assert model.from_yaml(text).x == value
    instance.save(tmp_path / "config.yaml", include_secrets=True)
    assert model.from_yaml((tmp_path / "config.yaml").read_text()) == instance


def test_enum_with_a_tuple_as_value() -> None:
    class Config(Schema):
        pair: Pair

    assert yamling.load_yaml(Config(pair=Pair.ONE).model_dump_yaml(), mode="safe") == {
        "pair": [1, "a"]
    }


def test_example_yaml_is_plain() -> None:
    class Config(Schema):
        color: Color = Color.RED
        path: Path = Path("a")
        pair: tuple[int, int] = (1, 2)

    assert "python" not in create_yaml_description(Config, validate=True)
    docs = Config().model_dump_markdown(display_mode="yaml", serialization_mode="python")
    assert "!!python" not in docs
    assert "!!python" not in Config.dump_markdown_schema(display_mode="yaml")


HOSTILE = "!!python/object/apply:os.mkdir [{path}]"


@pytest.mark.parametrize(
    "tag",
    [
        HOSTILE,
        "!!python/object/new:os.mkdir [{path}]",
        "!!python/object/apply:subprocess.check_call [[mkdir, {path}]]",
        "!!python/name:os.mkdir",
        "!!python/module:os",
        "!!python/object:os.system {{}}",
    ],
)
def test_python_tags_are_rejected(tag: str, tmp_path: Path) -> None:
    class Config(Schema):
        x: Any = None

    marker = tmp_path / "marker"
    text = f"x: {tag.format(path=marker)}\n"
    with pytest.raises(yamling.YAMLError, match="could not determine a constructor"):
        Config.from_yaml(text)
    assert not marker.exists()


@pytest.mark.parametrize("key", ["INHERIT: base.yaml", "x: !include base.yaml"])
def test_python_tags_in_referenced_files_are_rejected(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Config(Schema):
        x: Any = None

    monkeypatch.chdir(tmp_path)
    base = tmp_path / "base.yaml"
    base.write_text("x: 5\n")
    config = Config.from_yaml(f"{key}\n", inherit_path=tmp_path, config_tags=True)
    assert config.x in (5, {"x": 5})
    marker = tmp_path / "marker"
    base.write_text(f"x: {HOSTILE.format(path=marker)}\n")
    with pytest.raises(yamling.YAMLError):
        Config.from_yaml(f"{key}\n", inherit_path=tmp_path, config_tags=True)
    assert not marker.exists()


def test_env_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    class Config(Schema):
        port: int

    monkeypatch.setenv("SCHEMEZ_TEST_PORT", "8080")
    text = "port: !ENV SCHEMEZ_TEST_PORT\n"
    assert Config.from_yaml(text, config_tags=True).port == 8080  # noqa: PLR2004
    with pytest.raises(yamling.YAMLError, match="could not determine a constructor"):
        Config.from_yaml(text)
    with pytest.raises(ValidationError):
        Config.from_yaml("port: x\n")


@pytest.mark.parametrize("options", ["", ", mode: w"])
def test_include_needs_config_tags(options: str, tmp_path: Path) -> None:
    class Config(Schema):
        x: Any = None

    file = tmp_path / "file.yaml"
    file.write_text("y: 5\n")
    tag = f"!include {{urlpath: '{file.as_posix()}'{options}}}"
    with pytest.raises(yamling.YAMLError, match="could not determine a constructor"):
        Config.from_yaml(f"x: {tag}\n")
    with pytest.raises(ValidationError, match="could not determine a constructor"):
        YAMLCode(code=f"x: {tag}\n")
    (tmp_path / "base.yaml").write_text(f"x: {tag}\n")
    with pytest.raises(yamling.YAMLError, match="could not determine a constructor"):
        Config.from_yaml("INHERIT: base.yaml\n", inherit_path=tmp_path)
    assert file.read_text() == "y: 5\n"
