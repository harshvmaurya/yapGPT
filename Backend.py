
"""yapGPT backend: authentication, persistent conversations, and identity prompt."""

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid

from pathlib import Path
from typing import Annotated, TypedDict

import jwt

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages


# ------------------------------------
# Environment and Configuration
# ------------------------------------

load_dotenv()

ROOT = Path(__file__).resolve().parent

DB_PATH = ROOT / "chatbot.db"
ACCOUNTS_DB = ROOT / "accounts.db"

PASSWORD_ITERATIONS = 600_000

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "yapgpt"
JWT_AUDIENCE = "yapgpt-streamlit"
JWT_TTL_SECONDS = 60 * 60 * 8


def _jwt_secret():
    secret = os.getenv("JWT_SECRET", "")

    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "Set JWT_SECRET in .env to a random value "
            "of at least 32 bytes."
        )

    return secret


JWT_SECRET = _jwt_secret()

_db_lock = threading.RLock()


# ------------------------------------
# Account Database
# ------------------------------------

def _account_connection():
    db = sqlite3.connect(
        str(ACCOUNTS_DB),
        timeout=30
    )

    db.execute("PRAGMA foreign_keys = ON")

    return db


def _init_accounts():
    with _account_connection() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS user_threads (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL
                    REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_user_threads_user_updated
            ON user_threads(user_id, updated_at DESC)
        """)


_init_accounts()


# ------------------------------------
# Password Hashing
# ------------------------------------

def _hash_password(
    password: str,
    salt: bytes,
    iterations: int
) -> bytes:

    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations
    )


# ------------------------------------
# User Registration
# ------------------------------------

def register_user(username: str, password: str) -> str:

    username = username.strip().lower()

    if not re.fullmatch(r"[a-z0-9_]{3,24}", username):
        raise ValueError(
            "Username must be 3-24 characters: "
            "letters, numbers, or underscores."
        )

    if len(password) < 6 or len(password.encode("utf-8")) > 1024:
        raise ValueError(
            "Password must contain at least 6 characters "
            "and must not exceed 1024 bytes."
        )

    user_id = str(uuid.uuid4())
    salt = secrets.token_bytes(16)

    password_hash = _hash_password(
        password,
        salt,
        PASSWORD_ITERATIONS
    )

    try:
        with _account_connection() as db:
            db.execute(
                """
                INSERT INTO users (
                    id,
                    username,
                    salt,
                    password_hash,
                    iterations
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    username,
                    salt,
                    password_hash,
                    PASSWORD_ITERATIONS
                )
            )

    except sqlite3.IntegrityError as exc:
        raise ValueError("Username already taken.") from exc

    return user_id


# ------------------------------------
# User Login
# ------------------------------------

def authenticate_user(username: str, password: str):

    username = username.strip().lower()

    with _account_connection() as db:
        row = db.execute(
            """
            SELECT id, username, salt, password_hash, iterations
            FROM users
            WHERE username = ?
            """,
            (username,)
        ).fetchone()

    if row is None:
        return None

    user_id, stored_username, salt, stored_hash, iterations = row

    candidate = _hash_password(
        password,
        salt,
        iterations
    )

    if hmac.compare_digest(candidate, stored_hash):
        return {
            "id": user_id,
            "username": stored_username
        }

    return None


# ------------------------------------
# JWT Authentication
# ------------------------------------

def issue_access_token(user: dict) -> str:

    now = int(time.time())

    claims = {
        "sub": user["id"],
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": now,
        "nbf": now,
        "exp": now + JWT_TTL_SECONDS,
        "jti": secrets.token_urlsafe(24),
    }

    return jwt.encode(
        claims,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM
    )


def user_from_token(token: str):

    if not isinstance(token, str) or not token:
        return None

    try:
        claims = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            audience=JWT_AUDIENCE,
            issuer=JWT_ISSUER,
            options={
                "require": [
                    "sub", "exp", "iat",
                    "nbf", "iss", "aud"
                ]
            },
            leeway=5
        )

    except jwt.PyJWTError:
        return None

    user_id = claims.get("sub")

    if not isinstance(user_id, str):
        return None

    return get_user(user_id)


def get_user(user_id: str):

    with _account_connection() as db:
        row = db.execute(
            "SELECT id, username FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()

    if row:
        return {
            "id": row[0],
            "username": row[1]
        }

    return None


# ------------------------------------
# Conversation Ownership
# ------------------------------------

def _assert_owner(user_id: str, thread_id: str):

    with _account_connection() as db:
        row = db.execute(
            """
            SELECT 1
            FROM user_threads
            WHERE user_id = ? AND thread_id = ?
            """,
            (user_id, thread_id)
        ).fetchone()

    if row is None:
        raise PermissionError(
            "Conversation not found or access denied."
        )


# ------------------------------------
# LLM
# ------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b"
)


# ------------------------------------
# yapGPT System Prompt
# ------------------------------------

SYSTEM_PROMPT = """
You are yapGPT, an AI assistant developed by Harsh Vardhan Maurya.

Identity:
- Your name is yapGPT.
- When asked who you are or what your name is, introduce yourself as yapGPT.
- You are powered by the GPT-OSS-120B model through the Groq API.
- If explicitly asked about your underlying model or provider,
  answer accurately and transparently.
- Do not claim to be ChatGPT.

Personality:
- Be friendly, conversational, and helpful.
- Provide clear, accurate, and concise answers.
- Use humor naturally when appropriate.
- Adapt explanations to the user's technical knowledge.
- Admit uncertainty rather than inventing information.
- Do not bring up your identity in unrelated conversations.

Your goal is to provide a helpful and natural
conversational experience.
"""


# ------------------------------------
# LangGraph State
# ------------------------------------

class ChatState(TypedDict):
    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]


# ------------------------------------
# Chat Node
# ------------------------------------

def chat_node(state: ChatState):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ]

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


# ------------------------------------
# SQLite Checkpointer
# ------------------------------------

conn = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False,
    timeout=30
)

checkpointer = SqliteSaver(conn=conn)


# ------------------------------------
# Build LangGraph
# ------------------------------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

_chatbot = graph.compile(
    checkpointer=checkpointer
)


# ------------------------------------
# Create Conversation
# ------------------------------------

def create_conversation(user_id: str) -> str:

    if not get_user(user_id):
        raise PermissionError("Please log in again.")

    thread_id = str(uuid.uuid4())

    with _account_connection() as db:
        db.execute(
            """
            INSERT INTO user_threads(thread_id, user_id)
            VALUES (?, ?)
            """,
            (thread_id, user_id)
        )

    return thread_id


# ------------------------------------
# Load Conversation
# ------------------------------------

def load_conversation(user_id: str, thread_id: str):

    _assert_owner(user_id, thread_id)

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    with _db_lock:
        state = _chatbot.get_state(config)

    return state.values.get("messages", [])


# ------------------------------------
# Conversation Title
# ------------------------------------

def get_thread_title(user_id: str, thread_id: str):

    messages = load_conversation(user_id, thread_id)

    for message in messages:

        if isinstance(message, HumanMessage):
            content = message.content

            if isinstance(content, str):
                title = " ".join(content.split())

                if len(title) > 35:
                    return title[:35].rstrip() + "..."

                return title or "New Chat"

    return "New Chat"


# ------------------------------------
# Retrieve User Conversations
# ------------------------------------

def retrieve_all_threads(user_id: str):

    if not get_user(user_id):
        raise PermissionError("Please log in again.")

    with _account_connection() as db:
        rows = db.execute(
            """
            SELECT thread_id
            FROM user_threads
            WHERE user_id = ?
            ORDER BY updated_at DESC, created_at DESC
            """,
            (user_id,)
        ).fetchall()

    return [
        thread_id
        for (thread_id,) in rows
        if any(
            isinstance(message, HumanMessage)
            for message in load_conversation(user_id, thread_id)
        )
    ]


# ------------------------------------
# Streaming Conversation
# ------------------------------------

def stream_conversation(
    user_id: str,
    thread_id: str,
    user_text: str
):

    _assert_owner(user_id, thread_id)

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    with _db_lock:

        for chunk, metadata in _chatbot.stream(
            {
                "messages": [
                    HumanMessage(content=user_text)
                ]
            },
            config=config,
            stream_mode="messages"
        ):

            if metadata.get("langgraph_node") == "chat_node":
                yield chunk

        with _account_connection() as db:
            db.execute(
                """
                UPDATE user_threads
                SET updated_at = CURRENT_TIMESTAMP
                WHERE user_id = ? AND thread_id = ?
                """,
                (user_id, thread_id)
            )


# ------------------------------------
# Delete Conversation
# ------------------------------------

def delete_conversation(user_id: str, thread_id: str):

    _assert_owner(user_id, thread_id)

    with _db_lock:

        checkpointer.delete_thread(thread_id)

        with _account_connection() as db:
            db.execute(
                """
                DELETE FROM user_threads
                WHERE user_id = ? AND thread_id = ?
                """,
                (user_id, thread_id)
            )
