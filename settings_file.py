"""Optional TOML settings file that fills in environment-variable defaults.

Every key maps to the environment variable of the same name: a key inside a
table is prefixed with the table name, so ``[cloudflare] reasoning_effort`` sets
``CLOUDFLARE_REASONING_EFFORT`` and ``[llm] fallback_providers`` sets
``LLM_FALLBACK_PROVIDERS``. Lists become comma-separated values and booleans
become ``true``/``false``.

Values that are already set in the environment (including ones loaded from
``.env``) win, so ``.env`` overrides the file on any overlapping setting.
Keep secrets such as API keys in ``.env``; the file is meant to be committed.
"""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, MutableMapping, Optional

DEFAULT_SETTINGS_FILE = Path(__file__).resolve().parent / "frozbot.toml"
SETTINGS_FILE_ENV = "FROZBOT_CONFIG_FILE"


class SettingsFileError(ValueError):
    """The settings file exists but cannot be used."""


@dataclass
class SettingsFileResult:
    path: Optional[Path] = None
    applied: list[str] = field(default_factory=list)
    overridden: list[str] = field(default_factory=list)


def _env_value(name: str, value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    if isinstance(value, list):
        if any(isinstance(item, (list, dict)) for item in value):
            raise SettingsFileError(f"{name}: lists may only contain plain values")
        return ",".join(_env_value(name, item) for item in value)
    raise SettingsFileError(f"{name}: unsupported value type {type(value).__name__}")


def flatten_settings(data: dict, prefix: str = "") -> dict[str, str]:
    """Flatten TOML tables into ENV_VAR_NAME -> string value."""
    flat: dict[str, str] = {}
    for key, value in data.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        name = name.upper().replace("-", "_").replace(".", "_")
        if isinstance(value, dict):
            flat.update(flatten_settings(value, name))
        else:
            flat[name] = _env_value(name, value)
    return flat


def apply_settings_file(
    path: Optional[os.PathLike | str] = None,
    environ: Optional[MutableMapping[str, str]] = None,
) -> SettingsFileResult:
    """Load the settings file and set every variable not already in the environment."""
    environ = os.environ if environ is None else environ
    if path is None:
        configured = environ.get(SETTINGS_FILE_ENV)
        path = Path(configured) if configured else DEFAULT_SETTINGS_FILE
    path = Path(path)
    result = SettingsFileResult()
    if not path.is_file():
        return result

    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise SettingsFileError(f"{path}: invalid TOML: {exc}") from exc

    result.path = path
    for name, value in flatten_settings(data).items():
        if name in environ:
            result.overridden.append(name)
        else:
            environ[name] = value
            result.applied.append(name)
    return result
