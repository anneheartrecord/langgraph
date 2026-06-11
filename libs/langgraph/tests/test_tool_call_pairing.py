"""Regression fixtures for the tool_call/ToolMessage pairing invariant (#7714).

A structurally valid message history pairs every ``AIMessage.tool_calls`` entry
with a downstream ``ToolMessage`` whose ``tool_call_id`` matches, and every
``ToolMessage`` with the ``AIMessage`` tool call that produced it.

Today no layer on the state path enforces this: ``add_messages`` accepts
broken pairings, and a compiled graph checkpoints and restores them without
error or warning. These tests pin that behavior down. If an opt-in validation
hook lands, the silent-pass assertions here are the ones to flip.
"""

import warnings
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import add_messages
from langgraph.graph.state import StateGraph

ORPHANED_TOOL_RESULT = [
    HumanMessage(content="check order 1000", id="1"),
    # tool_call_id matches no prior AIMessage.tool_calls entry
    ToolMessage(content='{"status": "shipped"}', tool_call_id="call_never_issued", id="2"),
    AIMessage(content="Order 1000 has shipped.", id="3"),
]

DANGLING_TOOL_CALL = [
    HumanMessage(content="check order 1000", id="1"),
    AIMessage(
        content="",
        tool_calls=[{"id": "call_0", "name": "check_order", "args": {"order_id": 1000}}],
        id="2",
    ),
    # no ToolMessage for call_0 anywhere downstream
    AIMessage(content="Order 1000 has shipped.", id="3"),
]


def _pairing_mismatches(messages: list) -> tuple[set[str], set[str]]:
    """Return (orphaned ToolMessage ids, dangling tool_call ids) in a history."""
    call_ids = {
        tool_call["id"]
        for message in messages
        if isinstance(message, AIMessage)
        for tool_call in message.tool_calls
    }
    result_ids = {
        message.tool_call_id for message in messages if isinstance(message, ToolMessage)
    }
    return result_ids - call_ids, call_ids - result_ids


def test_add_messages_accepts_orphaned_tool_message():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = add_messages([], ORPHANED_TOOL_RESULT)
    orphans, _ = _pairing_mismatches(result)
    assert orphans == {"call_never_issued"}
    assert caught == []


def test_add_messages_accepts_dangling_tool_call():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = add_messages([], DANGLING_TOOL_CALL)
    _, dangling = _pairing_mismatches(result)
    assert dangling == {"call_0"}
    assert caught == []


def test_pairing_mismatch_survives_checkpoint_roundtrip():
    class State(TypedDict):
        messages: Annotated[list, add_messages]

    graph = (
        StateGraph(State)
        .add_node("node", lambda state: {})
        .add_edge(START, "node")
        .add_edge("node", END)
        .compile(checkpointer=InMemorySaver())
    )

    for name, corrupt_messages in [
        ("orphaned", ORPHANED_TOOL_RESULT),
        ("dangling", DANGLING_TOOL_CALL),
    ]:
        config = {"configurable": {"thread_id": f"thread-{name}"}}
        graph.invoke({"messages": corrupt_messages}, config)
        restored = graph.get_state(config).values["messages"]
        orphans, dangling = _pairing_mismatches(restored)
        assert orphans or dangling, name
