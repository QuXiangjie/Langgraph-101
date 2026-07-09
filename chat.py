"""Interactive chat with the ReAct agent.

Adds two things the one-shot `react_agent.py` doesn't have:

  1. A REPL loop that reads your input and prints the agent's reply.
  2. Memory across turns via a LangGraph checkpointer. We recompile the
     graph from `react_agent.builder` with a `MemorySaver`, and every
     turn runs under the same `thread_id`, so the whole conversation
     history is restored automatically — you don't pass old messages
     back in yourself. (We import `builder` from agent.py.)

Run it:  .venv/bin/python chat.py
Quit with:  exit / quit / Ctrl-D / Ctrl-C
"""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

# Reuse the exact same graph definition; just add persistence.
from agent import builder

# MemorySaver keeps checkpoints in RAM (per thread). Swap for
# SqliteSaver / PostgresSaver to persist a conversation to disk/db.
memory = MemorySaver()
agent = builder.compile(checkpointer=memory)

# One conversation = one thread_id. Change it to start a fresh chat.
CONFIG = {"configurable": {"thread_id": "chat-1"}}


def main() -> None:
    print("Chat with the ReAct agent. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        # Only send the new message — the checkpointer supplies the history.
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=CONFIG,
        )
        print(f"Agent: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
