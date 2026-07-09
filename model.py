import os
from pathlib import Path

from langchain.tools import tool
from langchain.chat_models import init_chat_model


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from a sibling .env into os.environ.

    Kept dependency-free so it works without python-dotenv. Values in
    .env take precedence, so a stale shell export can't shadow them.
    """
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ[key.strip()] = value.strip().strip("'\"")


_load_dotenv()


model = init_chat_model(
    "claude-sonnet-4-5",
    temperature=0
)


# Define tools
@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a / b


# Augment the LLM with tools
tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
print(f"Tools available: {list(tools_by_name)}")
model_with_tools = model.bind_tools(tools)


