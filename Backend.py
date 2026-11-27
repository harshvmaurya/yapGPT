import sqlite3
from pathlib import Path
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver


# ============================================
# ENVIRONMENT AND LLM
# ============================================

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
)


# ============================================
# GRAPH STATE
# ============================================


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ============================================
# CHAT NODE
# ============================================


def chat_node(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# ============================================
# SQLITE CHECKPOINTER
# ============================================

DB_PATH = Path(__file__).resolve().parent / "chatbot.db"

conn = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False,
    timeout=30,
)

checkpointer = SqliteSaver(conn=conn)


# ============================================
# BUILD LANGGRAPH
# ============================================

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


# ============================================
# LOAD A CONVERSATION
# ============================================


def load_conversation(thread_id):
    config = {"configurable": {"thread_id": thread_id}}

    state = chatbot.get_state(config)
    return state.values.get("messages", [])


# ============================================
# GET CONVERSATION TITLE
# ============================================


def get_thread_title(thread_id):
    messages = load_conversation(thread_id)

    for message in messages:
        if isinstance(message, HumanMessage):
            content = message.content

            if isinstance(content, str):
                title = " ".join(content.split())

                if len(title) > 35:
                    return title[:35].rstrip() + "..."

                return title or "New Chat"

    return "New Chat"


# ============================================
# RETRIEVE SAVED CONVERSATIONS
# ============================================


def retrieve_all_threads():
    latest = {}

    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config["configurable"]["thread_id"]

        timestamp = checkpoint.checkpoint.get("ts", "")

        if thread_id not in latest or timestamp > latest[thread_id]:
            latest[thread_id] = timestamp

    ordered = sorted(
        latest,
        key=lambda thread_id: latest[thread_id],
        reverse=True,
    )

    return [
        thread_id
        for thread_id in ordered
        if any(
            isinstance(message, HumanMessage)
            for message in load_conversation(thread_id)
        )
    ]


# ============================================
# DELETE CONVERSATION
# ============================================


def delete_conversation(thread_id):
    """
    Permanently delete a conversation and
    its checkpoint history from SQLite.

    Raises an exception if deletion fails.
    """

    if not thread_id or not isinstance(thread_id, str):
        raise ValueError("A valid thread ID is required.")

    saved_threads = retrieve_all_threads()

    if thread_id not in saved_threads:
        raise ValueError("Conversation does not exist.")

    # Built-in LangGraph checkpoint deletion.
    checkpointer.delete_thread(thread_id)

    return True
