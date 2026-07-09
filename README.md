# Langgraph-101

A minimal ReAct arithmetic agent built with [LangGraph](https://github.com/langchain-ai/langgraph), split into small single-responsibility modules.

The agent loops `llm_call ⇄ tool_node` — the model decides *which* tool to call, deterministic tools do the actual math — until the model replies in plain text.

## Layout

| File | Role |
|------|------|
| `state.py` | `MessagesState` — the shared message list flowing between nodes |
| `model.py` | the chat model + the `add` / `multiply` / `divide` tools |
| `modelnode.py` | `llm_call` node — the LLM picks a tool or answers |
| `toolnode.py` | `tool_node` node — runs the requested tool |
| `endlogic.py` | `should_continue` — loop back to the tool, or stop |
| `agent.py` | wires the nodes into the graph and exposes `builder` |
| `chat.py` | interactive REPL with cross-turn memory (a `MemorySaver` checkpointer) |
| `compiled/` | earlier single-file versions of the agent |
| `test/` | scratch tests |

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -U langgraph langchain langchain-anthropic

# copy the template and add your key
cp .env.example .env      # then edit .env: ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
# one-shot demo
.venv/bin/python agent.py

# interactive chat (remembers the conversation via a thread_id)
.venv/bin/python chat.py
```

Quit the chat with `exit` / `quit` / Ctrl-D / Ctrl-C.
