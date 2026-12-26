"""Generate test data that conforms to JSON Schema specifications.

Based on code from pydantic-ais TestModel, credits to them.
"""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
import math
import re
import string
from typing import Any


_CHARS = string.ascii_letters + string.digits + string.punctuation


class SchemaDataGenerator:
    """Generate test data that matches a JSON schema.

    This tries to generate the minimal viable data for the schema while respecting
    all constraints and preferences defined in the schema.

    Example:
        ```python
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 3},
                "age": {"type": "integer", "minimum": 0}
            },
            "required": ["name"]
        }
        generator = SchemaDataGenerator(schema)
        data = generator.generate()  # {"name": "abc", "age": 0}
        ```
    """

    def __init__(self, schema: dict[str, Any], *, seed: int = 0):
        """Initialize with a JSON schema and optional seed.

        Args:
            schema: The JSON schema to generate data for
            seed: Seed for deterministic generation (default: 0)
        """
        self.schema = schema
        self.defs = schema.get("$defs", {})
        self.seed = seed
        # `$defs` being expanded right now, and the `$defs` each one can reach: union options
        # that lead back into an expanding definition are skipped, so recursive schemas
        # (e.g. a config union whose members contain the union) terminate.
        self._expanding: list[str] = []
        self._reachable = _reachable_defs(self.defs)

    def generate(self) -> Any:
        """Generate data that matches the JSON schema.

        Returns:
            Generated data that conforms to the schema
        """
        return self._gen_any(self.schema)

    def generate_minimal(self) -> Any:
        """Generate minimal valid data for the schema.

        This generates the smallest possible valid data:
        - Only required fields for objects
        - Minimum lengths for strings/arrays
        - Minimum values for numbers

        Returns:
            Minimal valid data that conforms to the schema
        """
        # Use seed=0 to ensure minimal generation
        original_seed = self.seed
        self.seed = 0
        try:
            return self._gen_any(self.schema)
        finally:
            self.seed = original_seed

    def generate_maximal(self) -> Any:
        """Generate maximal valid data for the schema.

        This generates larger valid data where possible:
        - All optional fields for objects
        - Maximum lengths for strings/arrays (capped at reasonable limits)
        - Maximum values for numbers

        Returns:
            Maximal valid data that conforms to the schema
        """
        # Use higher seed to trigger more generation
        original_seed = self.seed
        self.seed = max(100, self.seed)
        try:
            return self._gen_any_maximal(self.schema)
        finally:
            self.seed = original_seed

    def _gen_any(self, schema: dict[str, Any]) -> Any:  # noqa: PLR0911
        """Generate data for any JSON Schema type."""
        # Preference hierarchy: const > enum > examples > generated
        if "const" in schema:  # falsy consts (0, False, "", None) count too
            return schema["const"]
        if enum := schema.get("enum"):
            return enum[self.seed % len(enum)]
        if examples := schema.get("examples"):
            return examples[self.seed % len(examples)]
        if ref := schema.get("$ref"):
            return self._expand_ref(ref, maximal=False)
        # `oneOf` is how pydantic writes discriminated unions
        if options := schema.get("anyOf") or schema.get("oneOf"):
            return self._gen_any(self._pick(options, maximal=False))

        match schema.get("type"):
            case None:
                # if there's no type or ref, fallback to string
                return _char(seed=self.seed)
            case "object":
                return self._object_gen(schema)
            case "string":
                return _str_gen(schema, seed=self.seed)
            case "integer":
                return _int_gen(schema, seed=self.seed)
            case "number":
                return _float_gen(schema, seed=self.seed)
            case "boolean":
                return _bool_gen(seed=self.seed)
            case "array":
                return self._array_gen(schema)
            case "null":
                return None
            case list() as ls:
                # Handle union types like ["string", "null"]
                if non_null_types := [t for t in ls if t != "null"]:
                    selected_type = non_null_types[self.seed % len(non_null_types)]
                    return self._gen_any({**schema, "type": selected_type})
                return None
            case _ as type_:
                msg = f"Unknown type: {type_}"
                raise NotImplementedError(msg)

    def _gen_any_maximal(self, schema: dict[str, Any]) -> Any:  # noqa: PLR0911
        """Generate maximal data for any JSON Schema type."""
        # Same preference hierarchy, but with maximal generation
        if "const" in schema:  # falsy consts (0, False, "", None) count too
            return schema["const"]
        if enum := schema.get("enum"):
            # For maximal, pick the last enum value
            return enum[-1]
        if examples := schema.get("examples"):
            # For maximal, pick the last example
            return examples[-1]
        if ref := schema.get("$ref"):
            return self._expand_ref(ref, maximal=True)
        if options := schema.get("anyOf") or schema.get("oneOf"):
            # Pick the last option for maximal
            return self._gen_any_maximal(self._pick(options, maximal=True))

        match schema.get("type"):
            case None:
                return _char(seed=self.seed)
            case "object":
                return self._object_gen_maximal(schema)
            case "string":
                return _str_gen_maximal(schema, seed=self.seed)
            case "integer":
                return _int_gen_maximal(schema)
            case "number":
                return _float_gen(schema, maximal=True)
            case "boolean":
                return True  # Always true for maximal
            case "array":
                return self._array_gen_maximal(schema)
            case "null":
                return None
            case list() as ls:
                if non_null_types := [t for t in ls if t != "null"]:
                    # Pick the last non-null type
                    selected_type = non_null_types[-1]
                    return self._gen_any_maximal({**schema, "type": selected_type})
                return None
            case _ as type_:
                msg = f"Unknown type: {type_}"
                raise NotImplementedError(msg)

    def _object_gen(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Generate data for a JSON Schema object."""
        required = set(schema.get("required", []))
        data: dict[str, Any] = {}

        if properties := schema.get("properties"):
            for key, value in properties.items():
                # Consts too: a discriminator with a default is not required, but a union
                # member cannot be told apart without it.
                if key in required or "const" in value:
                    data[key] = self._gen_any(value)

        if addition_props := schema.get("additionalProperties"):
            add_prop_key = self._additional_prop_key(schema, maximal=False)
            while add_prop_key in data:
                add_prop_key += "_"
            if addition_props is True:
                data[add_prop_key] = _char(seed=self.seed)
            elif self._terminates(addition_props):  # optional entry: skip it if recursive
                data[add_prop_key] = self._gen_any(addition_props)

        return data

    def _object_gen_maximal(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Generate maximal data for a JSON Schema object."""
        required = set(schema.get("required", []))
        data: dict[str, Any] = {}

        if properties := schema.get("properties"):
            # Generate all properties, except optional ones that would recurse forever
            for key, value in properties.items():
                if key in required or self._terminates(value):
                    data[key] = self._gen_any_maximal(value)

        if addition_props := schema.get("additionalProperties"):
            add_prop_key = self._additional_prop_key(schema, maximal=True)
            while add_prop_key in data:
                add_prop_key += "_"
            if addition_props is True:
                data[add_prop_key] = _char(seed=self.seed)
            elif self._terminates(addition_props):  # optional entry: skip it if recursive
                data[add_prop_key] = self._gen_any_maximal(addition_props)

        return data

    def _additional_prop_key(self, schema: dict[str, Any], *, maximal: bool) -> str:
        """Key name for `additionalProperties`, respecting `propertyNames` if present."""
        if isinstance(prop_names := schema.get("propertyNames"), dict):
            # propertyNames always describes string keys even when `type` is omitted
            key_schema = {"type": "string", **prop_names}
            key = self._gen_any_maximal(key_schema) if maximal else self._gen_any(key_schema)
            return str(key)
        return "example_name"

    def _expand_ref(self, ref: str, *, maximal: bool) -> Any:
        key = _def_key(ref)
        if key in self._expanding:
            msg = f"Schema has no finite instance: {key!r} requires itself"
            raise ValueError(msg)
        self._expanding.append(key)
        try:
            if maximal:
                return self._gen_any_maximal(self.defs[key])
            return self._gen_any(self.defs[key])
        finally:
            self._expanding.pop()

    def _terminates(self, schema: dict[str, Any]) -> bool:
        """Whether generating `schema` cannot lead back into a definition being expanded."""
        refs = _refs_in(schema)
        for key in list(refs):
            refs |= self._reachable.get(key, set())
        return refs.isdisjoint(self._expanding)

    def _pick(self, options: list[dict[str, Any]], *, maximal: bool) -> dict[str, Any]:
        """Choose a union option (the last one for maximal data), skipping recursive ones."""
        candidates = [option for option in options if self._terminates(option)]
        if not candidates:
            expanding = ", ".join(self._expanding)
            msg = f"Schema has no finite instance: every union option recurses into {expanding}"
            raise ValueError(msg)
        return candidates[-1] if maximal else candidates[self.seed % len(candidates)]

    def _array_gen(self, schema: dict[str, Any]) -> list[Any]:
        """Generate an array from a JSON Schema array type."""
        data: list[Any] = []
        unique_items = schema.get("uniqueItems")

        if prefix_items := schema.get("prefixItems"):
            for item in prefix_items:
                data.append(self._gen_any(item))
                if unique_items:
                    self.seed += 1

        items_schema = schema.get("items", {})
        if (min_items := schema.get("minItems", 0)) > len(data):
            for _ in range(min_items - len(data)):
                data.append(self._gen_any(items_schema))
                if unique_items:
                    self.seed += 1
        elif items_schema and self._terminates(items_schema):
            # if there is an `items` schema, add an item unless it would break `maxItems`
            # (or recurse forever: `kids: list[Tree]` is fine empty)
            max_items = schema.get("maxItems")
            if max_items is None or max_items > len(data):
                data.append(self._gen_any(items_schema))
                if unique_items:
                    self.seed += 1

        return data

    def _array_gen_maximal(self, schema: dict[str, Any]) -> list[Any]:
        """Generate maximal array data."""
        data: list[Any] = []
        unique_items = schema.get("uniqueItems")

        if prefix_items := schema.get("prefixItems"):
            for item in prefix_items:
                data.append(self._gen_any_maximal(item))
                if unique_items:
                    self.seed += 1

        items_schema = schema.get("items", {})
        max_items = schema.get("maxItems")

        # Fill to max capacity (capped at a reasonable limit), else a reasonable default
        target = min(max_items, 20) if max_items is not None else max(schema.get("minItems", 1), 5)
        # Items beyond `minItems` are optional: none if they would recurse forever
        if not self._terminates(items_schema):
            target = max(schema.get("minItems", 0), len(data))
        while len(data) < target:
            data.append(self._gen_any_maximal(items_schema))
            if unique_items:
                self.seed += 1

        return data


def _def_key(ref: str) -> str:
    return re.sub(r"^#/\$defs/", "", ref)


def _refs_in(schema: Any) -> set[str]:
    """The `$defs` keys referenced anywhere inside `schema` (not following the references)."""
    match schema:
        case dict():
            refs = {_def_key(ref)} if isinstance(ref := schema.get("$ref"), str) else set()
            for value in schema.values():
                refs |= _refs_in(value)
            return refs
        case list():
            return set().union(*(_refs_in(item) for item in schema))
        case _:
            return set()


def _reachable_defs(defs: dict[str, Any]) -> dict[str, set[str]]:
    """For each `$defs` key, every key reachable from it by following references."""
    direct = {key: _refs_in(schema) for key, schema in defs.items()}
    reachable: dict[str, set[str]] = {}
    for key in defs:
        seen: set[str] = set()
        todo = list(direct[key])
        while todo:
            ref = todo.pop()
            if ref not in seen:
                seen.add(ref)
                todo.extend(direct.get(ref, ()))
        reachable[key] = seen
    return reachable


def _format_str(fmt: str, seed: int) -> str | None:  # noqa: PLR0911
    """Generate a valid string for a JSON Schema `format`, or None if unknown."""
    match fmt:
        case "date":
            return (date(2024, 1, 1) + timedelta(days=seed)).isoformat()
        case "date-time":
            dt = datetime(2024, 1, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=seed)
            return dt.isoformat().replace("+00:00", "Z")
        case "time":
            dt = datetime(2024, 1, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=seed)
            return dt.time().isoformat()
        case "duration":
            return f"PT{seed + 1}S"
        case "email" | "idn-email":
            return f"user{seed}@example.com"
        case "uri" | "iri" | "uri-reference":
            return f"https://example.com/resource{seed}"
        case "uuid" | "uuid1" | "uuid3" | "uuid4" | "uuid5" | "uuid6" | "uuid7" | "uuid8":
            version = fmt.removeprefix("uuid") or "4"
            return f"12345678-1234-{version}234-8234-12345678{seed % 10000:04d}"
        case "ipv4" | "ipv4interface" | "ipvanyaddress" | "ipvanyinterface":
            return f"192.0.2.{seed % 254 + 1}"
        case "ipv6" | "ipv6interface":
            return f"2001:db8::{seed % 65535 + 1:x}"
        case "ipv4network" | "ipvanynetwork":
            return "192.0.2.0/24"
        case "ipv6network":
            return "2001:db8::/32"
        case "hostname" | "idn-hostname":
            return f"host{seed}.example.com"
        case "json-pointer":
            return f"/item/{seed}"
        case "byte":
            return "YQ=="
        case "regex":
            return "^a+$"
        case "path":
            return f"/tmp/file{seed}.txt"
        case _:
            return None


def _formatted(schema: dict[str, Any], seed: int) -> str | None:
    """The string for the `format` of a schema, if there is one within the length limits."""
    value = _format_str(schema.get("format", ""), seed)
    if value is None or len(value) < schema.get("minLength", 0):
        return None
    return value if len(value) <= schema.get("maxLength", len(value)) else None


def _repeat_to_length(unit: str, length: int) -> str:
    """Repeat `unit` and slice so the result has exact length `length`."""
    if length <= 0:
        return ""
    return (unit * (length // len(unit) + 1))[:length]


def _str_gen(schema: dict[str, Any], seed: int = 0) -> str:
    """Generate a string from a JSON Schema string type."""
    if schema.get("maxLength") == 0:
        return ""
    if (formatted := _formatted(schema, seed)) is not None:
        return formatted
    max_len = schema.get("maxLength")
    if (min_len := schema.get("minLength")) is not None:
        return _repeat_to_length(_char(seed=seed), min_len)
    val = _char(seed=seed)
    if max_len is not None and len(val) > max_len:
        return val[:max_len]
    return val


def _str_gen_maximal(schema: dict[str, Any], seed: int = 0) -> str:
    """Generate maximal string data."""
    if schema.get("maxLength") == 0:
        return ""
    if (formatted := _formatted(schema, seed)) is not None:
        return formatted
    min_len = schema.get("minLength", 1)
    if (max_len := schema.get("maxLength")) is not None:
        effective_max = max(min_len, min(max_len, 100)) if min_len <= max_len else max_len
        return _repeat_to_length(_char(seed=seed), effective_max)
    return _repeat_to_length(_char(seed=seed), max(min_len, 10))


def _round_up(value: float, step: int) -> int:
    """The first multiple of `step` from `value` on, exact for big integers."""
    return -int(-value // step) * step


def _round_down(value: float, step: int) -> int:
    """The last multiple of `step` up to `value`, exact for big integers."""
    return int(value // step) * step


def _int_gen(schema: dict[str, Any], seed: int = 0) -> int:  # noqa: PLR0911
    """Generate an integer from a JSON Schema integer type."""
    maximum = schema.get("maximum")
    if maximum is None:
        exc_max = schema.get("exclusiveMaximum")
        if exc_max is not None:
            maximum = exc_max - 1

    minimum = schema.get("minimum")
    if minimum is None:
        exc_min = schema.get("exclusiveMinimum")
        if exc_min is not None:
            minimum = exc_min + 1

    if (step := schema.get("multipleOf")) and step > 0 and float(step).is_integer():
        step_int = int(step)
        if minimum is not None and maximum is not None:
            first = _round_up(minimum, step_int)
            last = _round_down(maximum, step_int)
            if first <= last:
                count = (last - first) // step_int + 1
                return first + (seed % count) * step_int
        elif minimum is not None:
            return _round_up(minimum, step_int) + seed * step_int
        elif maximum is not None:
            return _round_down(maximum, step_int) - seed * step_int
        else:
            return seed * step_int

    if minimum is not None and maximum is not None:
        return minimum + seed % (maximum - minimum + 1)
    if minimum is not None:
        return minimum + seed
    if maximum is not None:
        return maximum - seed
    return seed


def _float_gen(schema: dict[str, Any], seed: int = 0, *, maximal: bool = False) -> float:
    """Generate a float: the same as for an integer, if the limits have room for that."""
    low = schema.get("minimum", schema.get("exclusiveMinimum"))
    high = schema.get("maximum", schema.get("exclusiveMaximum"))
    if (step := schema.get("multipleOf")) and step > 0:
        d_step = Decimal(str(step))
        k_min: int | None = None
        if low is not None:
            k_low = Decimal(str(low)) / d_step  # exact, 0.3 / 0.1 isn't 3 for floats
            k_min = math.ceil(k_low) if "minimum" in schema else math.floor(k_low) + 1
        k_max: int | None = None
        if high is not None:
            k_high = Decimal(str(high)) / d_step
            k_max = math.floor(k_high) if "maximum" in schema else math.ceil(k_high) - 1
        if k_min is not None and k_max is not None and k_min <= k_max:
            k = k_max if maximal else k_min + seed % (k_max - k_min + 1)
        elif k_max is not None:
            k = k_max if maximal else k_max - seed
        elif k_min is not None:
            k = k_min + max(1, int(1000 / step)) if maximal else k_min + seed
        else:
            k = max(1, int(1000 / step)) if maximal else seed
        return float(Decimal(k) * d_step)

    if low is not None and high is not None:
        # An exclusive limit is moved by 1, as for integers
        minimum = low if "minimum" in schema else low + 1
        maximum = high if "maximum" in schema else high - 1
        if maximum < minimum:  # 0 < x < 1
            return (low + high) / 2
        if maximal:
            return float(maximum)
        return float(minimum + seed % (math.floor(maximum - minimum) + 1))
    return float(_int_gen_maximal(schema) if maximal else _int_gen(schema, seed=seed))


def _bool_gen(seed: int = 0) -> bool:
    """Generate a boolean from a JSON Schema boolean type."""
    return bool(seed % 2)


def _char(seed: int = 0) -> str:
    """Generate a character sequence like Excel columns (a-z, aa-az, ...)."""
    chars = len(_CHARS)
    s = ""
    rem = seed // chars
    while rem > 0:
        s += _CHARS[(rem - 1) % chars]
        rem //= chars
    s += _CHARS[seed % chars]
    return s


def _int_gen_maximal(schema: dict[str, Any]) -> int:
    """Generate maximal integer data."""
    maximum = schema.get("maximum")
    if maximum is None:
        exc_max = schema.get("exclusiveMaximum")
        if exc_max is not None:
            maximum = exc_max - 1

    minimum = schema.get("minimum")
    if minimum is None:
        exc_min = schema.get("exclusiveMinimum")
        if exc_min is not None:
            minimum = exc_min + 1

    if (step := schema.get("multipleOf")) and step > 0 and float(step).is_integer():
        step_int = int(step)
        if maximum is not None:
            return _round_down(maximum, step_int)
        if minimum is not None:
            first = _round_up(minimum, step_int)
            return first + max(1, 1000 // step_int) * step_int
        return max(1, 1000 // step_int) * step_int

    if maximum is not None:
        return maximum

    if minimum is not None:
        # For maximal without max constraint, use reasonable large value
        return minimum + 1000
    return 1000  # Reasonable maximal default


if __name__ == "__main__":
    from agentpool import AgentsManifest

    data = AgentsManifest.generate_test_data(mode="maximal")
    print(data)
