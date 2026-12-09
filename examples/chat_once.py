"""Minimal example: send one message to the configured LLM and print the reply."""

from pathlib import Path
import sys

# 允许直接通过 `python examples/chat_once.py` 运行，无需手动设置 PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tui_agent import ConfigError, LLMClient, LLMError, load_config


def main() -> int:
    prompt = " ".join(sys.argv[1:]).strip() or "你好，请用一句话介绍你自己。"

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration error:\n{exc}", file=sys.stderr)
        return 1

    client = LLMClient(config)
    print(f"Using config: {config}")
    print(f"Prompt: {prompt}\n")

    try:
        reply = client.chat([{"role": "user", "content": prompt}])
    except LLMError as exc:
        print(f"LLM request failed: {exc}", file=sys.stderr)
        return 1

    print(f"Reply:\n{reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
