"""Syntax-validated code models (``schemez.code``)."""

from pydantic import ValidationError
import pytest

from schemez import JSONCode, PythonCode, TOMLCode, YAMLCode


@pytest.mark.parametrize(
    ("model", "valid", "invalid"),
    [
        (PythonCode, "def f():\n    return 1\n", "def f(:\n"),
        (JSONCode, '{"a": [1, 2]}', '{"a": [1, 2}'),
        (YAMLCode, "a:\n  - 1\n  - 2\n", "a: [1, 2\n"),
        (TOMLCode, 'a = 1\n[b]\nc = "x"\n', "a = = 1\n"),
    ],
)
def test_code_models_validate_syntax(model: type[PythonCode], valid: str, invalid: str) -> None:
    if model is not PythonCode:
        pytest.importorskip("yamling")
    assert model(code=valid).code == valid
    with pytest.raises(ValidationError, match="Invalid"):
        model(code=invalid)
