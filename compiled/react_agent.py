"""A ReAct agent built with LangGraph — everything in ONE file.

ReAct = Reason + Act: the model *reasons* about what to do, *acts* by
calling a tool, observes the result, and loops until it can answer in
plain text. In graph terms that's just a two-node cycle:

    START -> model_node --(tool call?)--> tool_node --> model_node
                          \--(no tool)--> END

Run it:  .venv/bin/python react_agent.py
"""

from typing import Annotated, Literal

from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# Load ANTHROPIC_API_KEY (and friends) from .env before building the model.
load_dotenv()


# ── 1. The model with tools ───────────────────────────────────────────
model = init_chat_model("claude-sonnet-4-6", temperature=0)


@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a * b


@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a / b


tools = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools}
# Binding the tools tells the model their names/schemas so it can emit
# structured tool calls — this is what makes the "Act" half of ReAct work.
model_with_tools = model.bind_tools(tools)


# ── 2. The state ──────────────────────────────────────────────────────
class MessagesState(TypedDict):
    """Graph state: a running list of messages.

    `add_messages` is a reducer — messages returned by a node are appended
    to (not replacing) the existing list, so the full ReAct trace grows
    as the loop runs.
    """

    messages: Annotated[list, add_messages]


# ── 3. The model node (the "Reason" step) ─────────────────────────────
SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful assistant that can do arithmetic using the provided tools."
)


def model_node(state: MessagesState) -> dict:
    """Call the tool-augmented LLM on the current conversation."""
    response = model_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}


# ── 4. The tool node (the "Act" step) ─────────────────────────────────
def tool_node(state: MessagesState) -> dict:
    """Execute every tool call requested in the last AI message."""
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        selected_tool = tools_by_name[tool_call["name"]]
        observation = selected_tool.invoke(tool_call["args"])
        results.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call["id"])
        )
    return {"messages": results}


# ── 5. The end logic (the routing decision) ───────────────────────────
def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
    """Route to the tools if the LLM asked for one, else stop.

    This conditional edge is what turns the graph into the ReAct loop:
    while the model keeps requesting tools we go back through `tool_node`;
    the moment it answers in plain text we finish.
    """
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tool_node"
    return "__end__"


# ── 6. Compile into a ReAct agent ─────────────────────────────────────
builder = StateGraph(MessagesState)
builder.add_node("model_node", model_node)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "model_node")
builder.add_conditional_edges(
    "model_node",
    should_continue,
    {"tool_node": "tool_node", "__end__": END},
)
builder.add_edge("tool_node", "model_node")

agent = builder.compile()


# ── 7. Run it ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Add 3 and 4, then multiply the result by 10, "
                    "then divide that by 2."
                )
            ]
        }
    )
    for message in result["messages"]:
        message.pretty_print()
