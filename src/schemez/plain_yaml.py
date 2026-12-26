"""YAML loader for text that isn't the user's own: plain data only (needs the `yaml` extra)."""

from typing import Any

import yaml


_SafeLoader: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class PlainLoader(_SafeLoader):  # type: ignore[misc]
    """Safe loader that stays one when yamling extends it.

    yamling adds its tags for files (`!include`) and environment variables (`!ENV`) in every
    mode. Here they are errors, like the tags for Python objects.
    """

    @classmethod
    def add_constructor(cls, tag: str, constructor: Any) -> None:
        if tag not in {"!include", "!ENV"}:
            super().add_constructor(tag, constructor)


def load_plain_yaml(text: str) -> Any:
    """Load YAML with plain data only.

    Raises:
        yaml.YAMLError: If the text isn't valid, or has other tags than those of YAML
    """
    return yaml.load(text, Loader=PlainLoader)
