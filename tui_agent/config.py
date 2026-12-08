"""API configuration loader and validator."""

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

DEFAULT_ENV_FILE = ".env"
ALLOWED_URL_SCHEMES = ("http", "https")


class ConfigError(ValueError):
    """Raised when required API configuration is missing or invalid."""


def mask_api_key(api_key: str) -> str:
    """Return a masked API key so full secrets are never printed."""
    # 短密钥直接全脱敏，避免前后端字符拼接后暴露过多信息
    if len(api_key) <= 8:
        return "***"
    return f"{api_key[:3]}***{api_key[-4:]}"


@dataclass(frozen=True)
class APIConfig:
    """Immutable API connection configuration."""

    base_url: str
    api_key: str
    model: str

    def __repr__(self) -> str:
        # 重写 __repr__（str() 也会回退到此处），防止打印或日志输出完整密钥
        return (
            f"APIConfig(base_url={self.base_url!r}, "
            f"api_key={mask_api_key(self.api_key)!r}, "
            f"model={self.model!r})"
        )


def _read_env_file(env_file: str | Path | None) -> dict[str, str]:
    """Read key-value pairs from a .env file without mutating os.environ."""
    if env_file is None:
        return {}

    path = Path(env_file)
    if not path.is_file():
        return {}

    raw_values = dotenv_values(path)
    # 过滤掉 .env 中只有键名没有赋值的项（dotenv_values 会将其解析为 None）
    return {key: value for key, value in raw_values.items() if value is not None}


def _validate_base_url(value: str) -> str | None:
    if not value:
        return "BASE_URL is missing or empty."
    if any(ch.isspace() for ch in value):
        return f"BASE_URL must not contain whitespace (got: {value!r})."

    parsed = urlparse(value)
    if parsed.scheme not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        return f"BASE_URL must be a valid http or https URL (got: {value!r})."
    return None


def _validate_api_key(value: str) -> str | None:
    if not value:
        return "API_KEY is missing or empty."
    if any(ch.isspace() for ch in value):
        # 错误信息中禁止回显 API_KEY 原值，防止密钥泄露到终端或日志
        return "API_KEY must not contain whitespace."
    return None


def _validate_model(value: str) -> str | None:
    if not value:
        return "MODEL is missing or empty."
    if "\n" in value or "\r" in value:
        return "MODEL must be a single-line value."
    return None


def load_config(
    env_file: str | Path | None = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> APIConfig:
    """Load and validate API configuration from a .env file and environment variables.

    Precedence: environment variables override values from the .env file.
    """
    file_values = _read_env_file(env_file)
    env_values = os.environ if environ is None else environ

    # 先加载 .env，再用环境变量覆盖，保证环境变量优先级更高且不修改全局 os.environ
    merged = {**file_values, **env_values}

    base_url = merged.get("BASE_URL", "").strip()
    api_key = merged.get("API_KEY", "").strip()
    model = merged.get("MODEL", "").strip()

    # 一次性收集全部校验错误，避免用户反复修一个再报一个
    errors = [
        error
        for error in (
            _validate_base_url(base_url),
            _validate_api_key(api_key),
            _validate_model(model),
        )
        if error is not None
    ]
    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise ConfigError(
            "Invalid API configuration:\n"
            f"{details}\n"
            "Please set them via environment variables or a .env file (see .env.example)."
        )

    return APIConfig(base_url=base_url, api_key=api_key, model=model)
