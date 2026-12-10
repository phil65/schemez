"""Schemez: main package.

Pydantic shim for config stuff.
"""

from importlib.metadata import version
from typing import TYPE_CHECKING

from schemez._lazy import lazy_exports


__version__ = version("schemez")
__title__ = "Schemez"

__author__ = "Philipp Temminghoff"
__author_email__ = "philipptemminghoff@googlemail.com"
__copyright__ = "Copyright (c) 2025 Philipp Temminghoff"
__license__ = "MIT"
__url__ = "https://github.com/phil65/schemez"


# Everything below loads on first access (``schemez.Schema``, ``from schemez import
# create_schema``), so ``from schemez import Schema`` or ``import schemez.functionschema``
# doesn't pay for code generation, storage, schema definitions and asyncio.
if TYPE_CHECKING:
    from schemez.schema import Schema, ConfigSchema
    from schemez.storage import ModelStore
    from schemez.code import PythonCode, JSONCode, TOMLCode, YAMLCode
    from schemez.schemadef.schemadef import (
        SchemaDef,
        SchemaField,
        ImportedSchemaDef,
        InlineSchemaDef,
    )
    from schemez.pydantic_types import ModelIdentifier, ModelTemperature, MimeType
    from schemez.functionschema.executable import create_executable, ExecutableFunction
    from schemez.functionschema import FunctionType, create_schema, FunctionSchema
    from schemez.functionschema.schema_generators import (
        create_schemas_from_callables,
        create_schemas_from_module,
        create_schemas_from_class,
        create_constructor_schema,
    )
    from schemez.functionschema.typedefs import (
        OpenAIFunctionDefinition,
        OpenAIFunctionTool,
        Property,
    )
    from schemez.code_generation import (
        SplitTypeAliasesResult,
        ToolCodeGenerator,
        ToolsetCodeGenerator,
        split_scalar_type_aliases,
    )
    from schemez.helpers import models_to_markdown_docs, openapi_to_code, jsonschema_to_code


if not TYPE_CHECKING:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "schemez.schema": ("Schema", "ConfigSchema"),
            "schemez.storage": ("ModelStore",),
            "schemez.code": ("PythonCode", "JSONCode", "TOMLCode", "YAMLCode"),
            "schemez.schemadef.schemadef": (
                "SchemaDef",
                "SchemaField",
                "ImportedSchemaDef",
                "InlineSchemaDef",
            ),
            "schemez.pydantic_types": ("ModelIdentifier", "ModelTemperature", "MimeType"),
            "schemez.functionschema.executable": ("create_executable", "ExecutableFunction"),
            "schemez.functionschema": ("FunctionType", "create_schema", "FunctionSchema"),
            "schemez.functionschema.schema_generators": (
                "create_schemas_from_callables",
                "create_schemas_from_module",
                "create_schemas_from_class",
                "create_constructor_schema",
            ),
            "schemez.functionschema.typedefs": (
                "OpenAIFunctionDefinition",
                "OpenAIFunctionTool",
                "Property",
            ),
            "schemez.code_generation": (
                "SplitTypeAliasesResult",
                "ToolCodeGenerator",
                "ToolsetCodeGenerator",
                "split_scalar_type_aliases",
            ),
            "schemez.helpers": ("models_to_markdown_docs", "openapi_to_code", "jsonschema_to_code"),
        },
    )


__all__ = [
    "ConfigSchema",
    "ExecutableFunction",
    "FunctionSchema",
    "FunctionType",
    "ImportedSchemaDef",
    "InlineSchemaDef",
    "JSONCode",
    "MimeType",
    "ModelIdentifier",
    "ModelStore",
    "ModelTemperature",
    "OpenAIFunctionDefinition",
    "OpenAIFunctionTool",
    "Property",
    "PythonCode",
    "Schema",
    "SchemaDef",
    "SchemaField",
    "SplitTypeAliasesResult",
    "TOMLCode",
    "ToolCodeGenerator",
    "ToolsetCodeGenerator",
    "YAMLCode",
    "__version__",
    "create_constructor_schema",
    "create_executable",
    "create_schema",
    "create_schemas_from_callables",
    "create_schemas_from_class",
    "create_schemas_from_module",
    "jsonschema_to_code",
    "models_to_markdown_docs",
    "openapi_to_code",
    "split_scalar_type_aliases",
]
