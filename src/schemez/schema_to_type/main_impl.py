"""Pydantic models from JSON schemas, at runtime."""

from typing import Any, TypeAliasType

from pydantic import BaseModel
from pydantic_core import to_json


_BASE_IMPORT = "from schemez_generated import SchemezBase\n"


def json_schema_to_pydantic_class[TBaseModel: BaseModel = BaseModel](
    json_schema: str | dict[str, Any],
    class_name: str | None = None,
    *,
    base_class: type[TBaseModel] = BaseModel,  # ty: ignore[invalid-parameter-default]
) -> type[TBaseModel]:
    """Create a Pydantic v2 model class from a JSON schema.

    Args:
        json_schema: The JSON schema to create a model from: an object with properties
        class_name: Name for the generated class: a capitalized identifier (default: from
            the title of the schema)
        base_class: Base class for the generated models

    Returns:
        A new Pydantic v2 model class based on the JSON schema

    Raises:
        ValueError: If the schema isn't valid or doesn't describe a class (an array, a
            union, an object without properties, ...)
    """
    import oxmodel

    source = json_schema if isinstance(json_schema, str) else to_json(json_schema)
    generated = oxmodel.generate(
        source, class_name=class_name, base_class="schemez_generated.SchemezBase"
    )
    # The base class may not be importable (local to a function): pass it in instead.
    code = generated.code.replace(_BASE_IMPORT, "")
    namespace: dict[str, Any] = {"__name__": "schemez_generated", "SchemezBase": base_class}
    exec(code, namespace)
    # Pydantic resolves annotations in the defining module, which exec'd code doesn't have.
    for value in list(namespace.values()):
        if isinstance(value, type) and value.__module__ == "schemez_generated":
            value.model_rebuild(_types_namespace=namespace)

    model = namespace.get(generated.names.get("#", ""))
    while isinstance(model, TypeAliasType):  # the schema is only a `$ref`
        model = model.__value__
    if isinstance(model, type) and issubclass(model, base_class):
        return model
    msg = f"Not the schema of an object with properties, so there is no model class: {model}"
    raise ValueError(msg)


if __name__ == "__main__":
    schema = {
        "$id": "https://example.com/person.schema.json",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Person",
        "type": "object",
        "properties": {
            "firstName": {"type": "string", "description": "The person's first name."},
            "lastName": {"type": "string", "description": "The person's last name."},
            "age": {
                "description": "Age in years, must be equal to or greater than zero.",
                "type": "integer",
                "minimum": 0,
            },
        },
    }
    model = json_schema_to_pydantic_class(schema)
    print(model)
