"""Unit tests for the API configuration module."""

from dataclasses import FrozenInstanceError
import os
from pathlib import Path

import pytest

from tui_agent.config import APIConfig, ConfigError, load_config, mask_api_key


def test_load_config_from_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Sample configuration\n"
        "BASE_URL = https://api.example.com/v1  \n"
        "API_KEY=sk-test-1234567890abcdef\n"
        'MODEL="gpt-4o-mini"\n',
        encoding="utf-8",
    )

    config = load_config(env_file=env_file, environ={})

    assert config == APIConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-test-1234567890abcdef",
        model="gpt-4o-mini",
    )


def test_load_config_from_environ_without_env_file(tmp_path: Path) -> None:
    missing_env_file = tmp_path / ".env"
    environ = {
        "BASE_URL": "http://localhost:11434/v1",
        "API_KEY": "sk-local-test-key",
        "MODEL": "llama3",
    }

    config = load_config(env_file=missing_env_file, environ=environ)

    assert config.base_url == "http://localhost:11434/v1"
    assert config.api_key == "sk-local-test-key"
    assert config.model == "llama3"


def test_load_config_uses_os_environ_and_does_not_mutate_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BASE_URL=https://api.from-file.com/v1\n"
        "API_KEY=sk-file-secret-9999\n"
        "MODEL=file-model\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("MODEL", "env-model")

    config = load_config(env_file=env_file)

    assert config.base_url == "https://api.from-file.com/v1"
    assert config.api_key == "sk-file-secret-9999"
    assert config.model == "env-model"
    # 确认 .env 文件中的值没有被写入进程全局 os.environ
    assert "BASE_URL" not in os.environ
    assert "API_KEY" not in os.environ


def test_environ_overrides_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BASE_URL=https://file.example.com/v1\n"
        "API_KEY=sk-file-1234567890\n"
        "MODEL=file-model\n",
        encoding="utf-8",
    )

    config = load_config(
        env_file=env_file,
        environ={"MODEL": "override-model", "BASE_URL": "https://env.example.com/v1"},
    )

    assert config.base_url == "https://env.example.com/v1"
    assert config.api_key == "sk-file-1234567890"
    assert config.model == "override-model"


def test_missing_all_fields_reports_all_errors() -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_config(env_file=None, environ={})

    message = str(exc_info.value)
    assert "BASE_URL is missing or empty." in message
    assert "API_KEY is missing or empty." in message
    assert "MODEL is missing or empty." in message
    assert ".env.example" in message


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("BASE_URL", None),
        ("BASE_URL", "   "),
        ("API_KEY", None),
        ("API_KEY", ""),
        ("MODEL", None),
        ("MODEL", "\t "),
    ],
)
def test_missing_or_blank_single_field(field: str, value: str | None) -> None:
    environ = {
        "BASE_URL": "https://api.example.com/v1",
        "API_KEY": "sk-valid-key-123456",
        "MODEL": "gpt-4o-mini",
    }
    if value is None:
        del environ[field]
    else:
        environ[field] = value

    with pytest.raises(ConfigError) as exc_info:
        load_config(env_file=None, environ=environ)

    assert f"{field} is missing or empty." in str(exc_info.value)


@pytest.mark.parametrize(
    "invalid_url",
    [
        "api.example.com/v1",
        "ftp://api.example.com/v1",
        "https://",
        "https://api.example.com /v1",
    ],
)
def test_invalid_base_url(invalid_url: str) -> None:
    environ = {
        "BASE_URL": invalid_url,
        "API_KEY": "sk-valid-key-123456",
        "MODEL": "gpt-4o-mini",
    }

    with pytest.raises(ConfigError) as exc_info:
        load_config(env_file=None, environ=environ)

    assert "BASE_URL" in str(exc_info.value)


def test_invalid_api_key_with_whitespace_does_not_leak_secret() -> None:
    secret_with_space = "sk-super-secret-value with-space"
    environ = {
        "BASE_URL": "https://api.example.com/v1",
        "API_KEY": secret_with_space,
        "MODEL": "gpt-4o-mini",
    }

    with pytest.raises(ConfigError) as exc_info:
        load_config(env_file=None, environ=environ)

    message = str(exc_info.value)
    assert "API_KEY must not contain whitespace." in message
    assert secret_with_space not in message
    assert "super-secret" not in message


def test_invalid_model_with_newline() -> None:
    environ = {
        "BASE_URL": "https://api.example.com/v1",
        "API_KEY": "sk-valid-key-123456",
        "MODEL": "gpt-4o\nmini",
    }

    with pytest.raises(ConfigError) as exc_info:
        load_config(env_file=None, environ=environ)

    assert "MODEL must be a single-line value." in str(exc_info.value)


@pytest.mark.parametrize(
    ("raw_key", "expected"),
    [
        ("", "***"),
        ("short", "***"),
        ("12345678", "***"),
        ("sk-1234567890abcd", "sk-***abcd"),
    ],
)
def test_mask_api_key(raw_key: str, expected: str) -> None:
    assert mask_api_key(raw_key) == expected


def test_api_config_repr_and_str_mask_api_key() -> None:
    secret = "sk-live-secret-9876543210"
    config = APIConfig(
        base_url="https://api.example.com/v1",
        api_key=secret,
        model="gpt-4o-mini",
    )

    assert secret not in repr(config)
    assert secret not in str(config)
    assert "sk-***3210" in repr(config)
    assert "sk-***3210" in str(config)


def test_api_config_is_immutable() -> None:
    config = APIConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-live-secret-9876543210",
        model="gpt-4o-mini",
    )

    with pytest.raises(FrozenInstanceError):
        config.model = "other-model"  # type: ignore[misc]
