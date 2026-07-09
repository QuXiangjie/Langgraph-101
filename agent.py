from langgraph.graph import StateGraph, START, END

from state import MessagesState
from modelnode import llm_call
from toolnode import tool_node
from endlogic import should_continue

# Build workflow
builder = StateGraph(MessagesState)

# Add nodes
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
builder.add_edge(START, "llm_call")
builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
builder.add_edge("tool_node", "llm_call")

# Compile the agent (no checkpointer — chat.py compiles its own with memory)
agent = builder.compile()


# Demo: only runs when executed directly, not on import.
if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    messages = [HumanMessage(content="Add 3 and 4.")]
    messages = agent.invoke({"messages": messages})
    for m in messages["messages"]:
        m.pretty_print()
