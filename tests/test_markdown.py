"""Tests for markdown conversion functionality."""

from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    ConfigDict,
    Field,
    Secret,
    SecretBytes,
    SecretStr,
    Tag,
    field_validator,
)
import pytest

from schemez import Schema
from schemez.markdown import (
    DEFAULT_TEMPLATE,
    _process_secret_str,
    instance_to_markdown,
    model_to_markdown,
    model_union_to_markdown,
    schema_to_markdown_context,
)


class Inner(Schema):
    """A nested model."""

    value: int = Field(default=0, description="Inner value")


class Outer(Schema):
    """An outer model with nested schema."""

    name: str = Field(min_length=1, max_length=50, description="Name field")
    count: int = Field(default=0, ge=0, description="A counter")
    inner: Inner | None = Field(default=None, examples=[{"value": 42}])


def test_schema_to_markdown_context_basic():
    """Test context extraction from schema."""
    context = schema_to_markdown_context(Outer)

    assert context["header_level"] == 1
    assert context["root"]["name"] == "Outer"
    assert context["root"]["description"] == "An outer model with nested schema."
    assert len(context["root"]["fields"]) == 3  # noqa: PLR2004
    assert "Inner" in context["nested_models"]


def test_schema_to_markdown_context_fields():
    """Test field extraction in context."""
    context = schema_to_markdown_context(Outer)
    fields = {f["name"]: f for f in context["root"]["fields"]}

    assert fields["name"]["required"] is True
    assert fields["name"]["type"] == "str"
    assert fields["name"]["description"] == "Name field"

    assert fields["count"]["required"] is False
    assert fields["count"]["default"] == "0"

    assert fields["inner"]["required"] is False
    assert "Inner" in fields["inner"]["type"]


def test_schema_to_markdown_context_constraints():
    """Test constraint extraction."""
    context = schema_to_markdown_context(Outer)

    assert "name" in context["root"]["constraints"]
    assert "min_length=`1`" in context["root"]["constraints"]["name"]
    assert "max_length=`50`" in context["root"]["constraints"]["name"]

    assert "count" in context["root"]["constraints"]
    assert "min=`0`" in context["root"]["constraints"]["count"]


def test_schema_to_markdown_context_examples():
    """Test example extraction."""
    context = schema_to_markdown_context(Outer)

    assert "inner" in context["root"]["examples"]
    assert {"value": 42} in context["root"]["examples"]["inner"]


def test_model_to_markdown_basic():
    """Test basic markdown generation."""
    md = model_to_markdown(Outer)

    assert "# Outer" in md
    assert "An outer model with nested schema." in md
    assert "| Name | Type | Required | Default | Description |" in md
    assert "`name`" in md
    assert "`count`" in md
    assert "`inner`" in md


def test_model_to_markdown_nested_models():
    """Test nested model section in markdown."""
    md = model_to_markdown(Outer)

    assert "# Nested Models" in md
    assert "## Inner" in md
    assert "A nested model." in md


def test_model_to_markdown_constraints_section():
    """Test constraints section in markdown."""
    md = model_to_markdown(Outer)

    assert "## Constraints" in md
    assert "min_length=`1`" in md
    assert "max_length=`50`" in md


def test_model_to_markdown_examples_section():
    """Test examples section in markdown."""
    md = model_to_markdown(Outer)

    assert "## Examples" in md


def test_model_to_markdown_header_level():
    """Test custom header level."""
    md = model_to_markdown(Outer, header_level=2)

    assert "## Outer" in md
    assert "### Inner" in md


def test_model_to_markdown_exclude_constraints():
    """Test excluding constraints section."""
    md = model_to_markdown(Outer, include_constraints=False)

    assert "Constraints" not in md


def test_model_to_markdown_exclude_examples():
    """Test excluding examples section."""
    md = model_to_markdown(Outer, include_examples=False)

    assert "Examples" not in md


def test_instance_to_markdown_basic():
    """Test instance markdown generation."""
    instance = Outer(name="test", count=5, inner=Inner(value=10))
    md = instance_to_markdown(instance)

    assert "# Outer" in md
    assert "# Current Values" in md
    assert "`name`" in md
    assert '"test"' in md


def test_instance_to_markdown_without_values():
    """Test instance markdown without values section."""
    instance = Outer(name="test")
    md = instance_to_markdown(instance, include_values=False)

    assert "Current Values" not in md


def test_schema_dump_markdown_schema_method():
    """Test class method on Schema."""
    md = Outer.dump_markdown_schema()

    assert "# Outer" in md
    assert "An outer model with nested schema." in md


def test_schema_model_dump_markdown_method():
    """Test instance method on Schema."""
    instance = Outer(name="test")
    md = instance.model_dump_markdown()

    assert "# Outer" in md
    assert "# Current Values" in md


def test_custom_template():
    """Test using a custom template."""
    custom_template = "# {{ root.name }}\n\nField count: {{ root.fields | length }}\n"
    md = model_to_markdown(Outer, template=custom_template)

    assert "# Outer" in md
    assert "Field count: 3" in md


def test_required_field_marker():
    """Test required field marker in table."""
    md = model_to_markdown(Outer)

    # name is required, should have checkmark
    lines = md.split("\n")
    name_line = next(line for line in lines if "`name`" in line)
    assert "✓" in name_line


def test_optional_field_no_marker():
    """Test optional field has no marker."""
    md = model_to_markdown(Outer)

    lines = md.split("\n")
    count_line = next(line for line in lines if "`count`" in line)
    # count has a default so not required - no checkmark after the type column
    assert count_line.count("✓") == 0


def test_no_excessive_blank_lines():
    """Test that output doesn't have excessive blank lines."""
    md = model_to_markdown(Outer)

    assert "\n\n\n" not in md


def test_default_template_is_valid():
    """Test that default template can be parsed."""
    from minijinja import Environment

    env = Environment(auto_escape_callback=lambda _name: None, pycompat=True)
    # Should not raise
    env.add_template("default", DEFAULT_TEMPLATE)


def test_model_to_markdown_python_code_mode():
    """Test python_code display mode."""
    md = model_to_markdown(Outer, display_mode="python_code")

    assert md.startswith("```")
    assert "class Outer(Schema):" in md
    assert '"""An outer model with nested schema."""' in md
    assert "name: str = Field" in md


def test_model_to_markdown_yaml_mode():
    """Test yaml display mode."""
    md = model_to_markdown(Outer, display_mode="yaml")

    # Should start with header
    assert md.startswith("# Outer")
    # Should contain docstring
    assert "An outer model with nested schema." in md
    # Should contain YAML code block
    assert "```" in md
    assert ".yaml#L" in md
    assert "name:" in md
    assert "count:" in md
    # Should have comments from schema
    assert "# Name field" in md or "# A counter" in md
    # Should not have example_name synthetic field
    assert "example_name" not in md


def test_instance_to_markdown_python_code_mode():
    """Test python_code display mode for instances."""
    instance = Outer(name="test", count=5)
    md = instance_to_markdown(instance, display_mode="python_code")

    assert md.startswith("```")
    assert "class Outer(Schema):" in md


def test_instance_to_markdown_yaml_mode():
    """Test yaml display mode for instances."""
    instance = Outer(name="test", count=5, inner=Inner(value=10))
    md = instance_to_markdown(instance, display_mode="yaml")

    # Should start with header
    assert md.startswith("# Outer")
    # Should contain docstring
    assert "An outer model with nested schema." in md
    # Should contain YAML code block
    assert "```" in md
    assert ".yaml#L" in md
    assert 'name: "test"' in md or "name: test" in md
    assert "count: 5" in md
    assert "inner:" in md
    assert "value: 10" in md
    # Should not have example_name synthetic field
    assert "example_name" not in md


def test_schema_class_methods_with_display_mode():
    """Test Schema class methods support display_mode parameter."""
    # Test class method
    md_python = Outer.dump_markdown_schema(display_mode="python_code")
    assert "class Outer(Schema):" in md_python

    md_yaml = Outer.dump_markdown_schema(display_mode="yaml")
    assert "name:" in md_yaml

    # Test instance method
    instance = Outer(name="test")
    md_python = instance.model_dump_markdown(display_mode="python_code")
    assert "class Outer(Schema):" in md_python

    md_yaml = instance.model_dump_markdown(display_mode="yaml")
    assert 'name: "test"' in md_yaml or "name: test" in md_yaml


def test_header_style_default():
    """Test default header style."""
    md = model_to_markdown(Outer, display_mode="python_code", header_style="default")

    # Default style uses path#L1-N format
    assert "#L1-" in md
    assert "tests.test_markdown.Outer" in md


def test_header_style_pymdownx():
    """Test pymdownx header style."""
    md = model_to_markdown(Outer, display_mode="python_code", header_style="pymdownx")

    # Pymdownx style uses title and linenums
    assert 'title="Outer"' in md
    assert 'linenums="1"' in md
    assert "```Outer" in md or "```py" in md


def test_header_style_yaml_mode():
    """Test header styles with yaml display mode."""
    # Default style
    md_default = model_to_markdown(Outer, display_mode="yaml", header_style="default")
    assert ".yaml#L1-" in md_default

    # Pymdownx style
    md_pymdownx = model_to_markdown(Outer, display_mode="yaml", header_style="pymdownx")
    assert 'title="Outer (YAML)"' in md_pymdownx
    assert "```yaml" in md_pymdownx


def test_header_style_instance():
    """Test header styles with instance markdown."""
    instance = Outer(name="test", count=5)

    # Default style
    md_default = instance_to_markdown(instance, display_mode="python_code", header_style="default")
    assert "#L1-" in md_default

    # Pymdownx style
    md_pymdownx = instance_to_markdown(
        instance, display_mode="python_code", header_style="pymdownx"
    )
    assert 'title="Outer"' in md_pymdownx
    assert 'linenums="1"' in md_pymdownx


def test_model_union_to_markdown_alias() -> None:
    type Models = Inner | Outer

    assert model_union_to_markdown(Models) == model_union_to_markdown(Inner | Outer)


def test_model_union_to_markdown_tagged_members() -> None:
    type TaggedInner = Annotated[Inner, Tag("inner")]

    tagged = TaggedInner | Annotated[Outer, Tag("outer")]
    assert model_union_to_markdown(tagged) == model_union_to_markdown(Inner | Outer)


def test_markdown_table_escapes_pipes_newlines_unions_and_honors_include_defaults() -> None:
    class Sub(Schema):
        size: int = Field(default=1, description="Size in cm.")

    class Config(Schema):
        name: str | None = Field(default=None, description="First line.\n\nSecond paragraph.")
        value: int | str = 3
        sub: Sub = Field(default_factory=Sub)

    md = Config().model_dump_markdown(include_defaults=False, include_values=False)
    assert "| Name | Type | Required | Description |" in md
    assert "| Default |" not in md
    assert r"| `name` | `str \| None` |  | First line. Second paragraph. |" in md
    assert r"| `value` | `int \| str` |  |  |" in md
    assert r"int \| str \| None" not in md

    md_with_values = Config(name="a|b\nc").model_dump_markdown(include_values=True)
    assert r'`"a\|b c"`' in md_with_values

    yaml_md = instance_to_markdown(Config(), display_mode="yaml", as_listitem=False)
    assert "name: null  # First line." in yaml_md
    assert "  size: 1  # Size in cm." in yaml_md


def _extract_yaml_block(markdown: str) -> str:
    return markdown.split("```")[1].split("\n", 1)[1]


def test_markdown_yaml_uses_aliases_with_comments_and_roundtrips() -> None:
    """YAML markdown docs use validation input names so comments attach and examples validate."""

    class Child(Schema):
        child_name: str = Field(default="kid", alias="childName", description="Child label")

    class Config(Schema):
        user_name: str = Field(default="nobody", alias="userName", description="Who it is")
        port: int = Field(default=1, description="Port number")
        alt_key: str = Field(
            default="a",
            validation_alias=AliasChoices("altKey", "alt"),
            description="Alt key",
        )
        out_only: str = Field(
            default="x",
            serialization_alias="outOnly",
            description="Serialization alias only",
        )
        child: Child = Field(default_factory=Child, alias="childConfig", description="Nested child")
        children: list[Child] = Field(default_factory=list, alias="childList")

    inst = Config(
        userName="phil",
        port=8080,
        altKey="k",
        out_only="y",
        childConfig=Child(childName="ada"),
        childList=[Child(childName="bob")],
    )
    inst_md = instance_to_markdown(inst, display_mode="yaml", as_listitem=False)
    assert "userName: phil  # Who it is" in inst_md
    assert "port: 8080  # Port number" in inst_md
    assert "altKey: k  # Alt key" in inst_md
    assert "out_only: y  # Serialization alias only" in inst_md
    assert "childConfig:  # Nested child" in inst_md
    assert "  childName: ada  # Child label" in inst_md
    assert "user_name:" not in inst_md
    assert "child_name:" not in inst_md
    assert Config.from_yaml(_extract_yaml_block(inst_md)) == inst

    model_md = model_to_markdown(Config, display_mode="yaml", as_listitem=False)
    assert "userName: nobody  # Who it is" in model_md
    assert "port: 1  # Port number" in model_md
    assert "childConfig:  # Nested child" in model_md
    assert "  childName: kid  # Child label" in model_md
    assert "user_name:" not in model_md
    assert Config.from_yaml(_extract_yaml_block(model_md)) == Config()


def test_markdown_yaml_respects_validate_by_alias_false() -> None:
    class Config(Schema):
        model_config = ConfigDict(validate_by_alias=False)

        user_name: str = Field(default="nobody", alias="userName", description="Who it is")

    inst_md = instance_to_markdown(Config(user_name="phil"), display_mode="yaml", as_listitem=False)
    assert "user_name: phil  # Who it is" in inst_md
    assert "userName:" not in inst_md
    assert Config.from_yaml(_extract_yaml_block(inst_md)) == Config(user_name="phil")


@pytest.mark.parametrize("serialization_mode", ["python", "json"])
def test_instance_to_markdown_yaml_masks_secrets(
    serialization_mode: Literal["json", "python"],
) -> None:
    """instance_to_markdown masks SecretStr/SecretBytes/Secret and never leaks values."""

    class Provider(Schema):
        api_key: SecretStr = Field(alias="apiKey", description="Provider key")

    class Cfg(Schema):
        name: str = "demo"
        api_key: SecretStr | None = None
        raw_bytes: SecretBytes | None = None
        pin: Secret[int] | None = None
        provider: Provider | None = Field(default=None, alias="providerCfg")
        keys: list[SecretStr] = Field(default_factory=list)
        by_id: dict[int, SecretStr] = Field(default_factory=dict)

    inst = Cfg(
        api_key=SecretStr("SUPER-SECRET"),
        raw_bytes=SecretBytes(b"BYTES-SECRET"),
        pin=Secret(123456),
        providerCfg=Provider(apiKey=SecretStr("NESTED-SECRET")),
        keys=[SecretStr("LIST-SECRET")],
        by_id={1: SecretStr("DICT-SECRET")},
    )
    md = instance_to_markdown(
        inst,
        display_mode="yaml",
        serialization_mode=serialization_mode,
        mask_value="REDACTED",
        as_listitem=False,
    )
    for leaked in (
        "SUPER-SECRET",
        "BYTES-SECRET",
        "123456",
        "NESTED-SECRET",
        "LIST-SECRET",
        "DICT-SECRET",
        "**********",
        "!!python/object",
    ):
        assert leaked not in md
    assert "api_key: REDACTED" in md
    assert "raw_bytes: REDACTED" in md
    assert "pin: REDACTED" in md
    assert "  apiKey: REDACTED  # Provider key" in md
    assert "- REDACTED" in md

    default_mask_md = instance_to_markdown(
        Cfg(api_key=SecretStr("SUPER-SECRET")),
        display_mode="yaml",
        serialization_mode=serialization_mode,
        as_listitem=False,
    )
    assert "SUPER-SECRET" not in default_mask_md
    assert "!ENV ENV_VAR_NAME" in default_mask_md

    unset_md = instance_to_markdown(
        Cfg(),
        display_mode="yaml",
        serialization_mode=serialization_mode,
        mask_value="REDACTED",
        as_listitem=False,
    )
    assert "api_key: null" in unset_md


def test_model_to_markdown_yaml_masks_nested_secrets_on_model_construct_fallback() -> None:
    """Nested SecretStr fields are masked even when model_validate falls back to model_construct."""

    class Leaf(Schema):
        token: SecretStr = Field(alias="apiToken", description="Leaf token")
        optional_token: SecretStr | None = Field(default=None, description="Optional token")

    class Root(Schema):
        name: str = Field(alias="rootName", description="Root name")
        leaf: Leaf = Field(alias="leafCfg", description="Nested leaf")
        leaves: list[Leaf] = Field(default_factory=list)

        @field_validator("name")
        @classmethod
        def _reject(cls, v: str) -> str:
            raise ValueError("force model_construct fallback")

    md = model_to_markdown(
        Root,
        display_mode="yaml",
        mode="maximal",
        mask_value="MASKED",
        as_listitem=False,
    )
    assert "rootName:" in md
    assert "leafCfg:  # Nested leaf" in md
    assert "  apiToken: MASKED  # Leaf token" in md
    assert "  optional_token: MASKED  # Optional token" in md

    # Direct _process_secret_str also recurses into nested models
    processed = _process_secret_str(
        {"name": "x", "leaf": {"token": "raw", "optional_token": None}, "leaves": [{"token": "r"}]},
        Root,
        mask_value="MASKED",
    )
    assert processed == {
        "name": "x",
        "leaf": {"token": "MASKED", "optional_token": "MASKED"},
        "leaves": [{"token": "MASKED"}],
    }
