"""yapGPT backend: local accounts, ownership-enforced conversations, LangGraph."""

import hashlib
import os
import time

import jwt
import hmac
import re
import secrets
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "chatbot.db"  # Keep the existing chat database.
ACCOUNTS_DB = ROOT / "accounts.db"  # New accounts/ownership database.
PASSWORD_ITERATIONS = 600_000
JWT_ALGORITHM = "HS256"
JWT_ISSUER = "yapgpt"
JWT_AUDIENCE = "yapgpt-streamlit"
JWT_TTL_SECONDS = 60 * 60 * 8


def _jwt_secret():
    secret = os.getenv("JWT_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "Set JWT_SECRET in .env to a cryptographically random value "
            "of at least 32 bytes before starting yapGPT."
        )
    return secret


JWT_SECRET = _jwt_secret()
_db_lock = threading.RLock()


def _account_connection():
    db = sqlite3.connect(str(ACCOUNTS_DB), timeout=30)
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
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS user_threads (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_user_threads_user_updated
            ON user_threads(user_id, updated_at DESC)
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS login_attempts (
                username TEXT PRIMARY KEY,
                failures INTEGER NOT NULL,
                blocked_until REAL NOT NULL
            )
        """)


_init_accounts()


def _hash_password(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


def register_user(username: str, password: str) -> str:
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{3,24}", username):
        raise ValueError(
            "Username must be 3–24 characters: letters, numbers, underscore."
        )
    if len(password) < 12 or len(password.encode("utf-8")) > 1024:
        raise ValueError("Password must be at least 12 characters (maximum 1024 bytes).")
    user_id = str(uuid.uuid4())
    salt = secrets.token_bytes(16)
    password_hash = _hash_password(password, salt, PASSWORD_ITERATIONS)
    try:
        with _account_connection() as db:
            db.execute(
                "INSERT INTO users(id, username, salt, password_hash, iterations) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, username, salt, password_hash, PASSWORD_ITERATIONS),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("Username already taken.") from exc
    return user_id


def authenticate_user(username: str, password: str):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{3,24}", username) or len(password.encode("utf-8")) > 1024:
        return None
    now = time.time()
    with _db_lock:
        with _account_connection() as db:
            attempt = db.execute("SELECT failures, blocked_until FROM login_attempts WHERE username = ?", (username,)).fetchone()
            if attempt and attempt[1] > now:
                return None
            if attempt and attempt[1] and attempt[1] <= now:
                db.execute("DELETE FROM login_attempts WHERE username = ?", (username,))
    with _account_connection() as db:
        row = db.execute(
            "SELECT id, username, salt, password_hash, iterations "
            "FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    salt, stored_hash, iterations = (row[2], row[3], row[4]) if row else (b"\0" * 16, b"\0" * 32, PASSWORD_ITERATIONS)
    valid = hmac.compare_digest(_hash_password(password, salt, iterations), stored_hash) and row is not None
    with _db_lock:
        with _account_connection() as db:
            if valid:
                db.execute("DELETE FROM login_attempts WHERE username = ?", (username,))
                return {"id": row[0], "username": row[1]}
            db.execute("INSERT INTO login_attempts VALUES (?, 1, 0) ON CONFLICT(username) DO UPDATE SET failures = failures + 1, blocked_until = CASE WHEN failures + 1 >= 5 THEN ? ELSE 0 END", (username, time.time() + 900))
    return None


def issue_access_token(user: dict) -> str:
    """Generate a signed, short-lived access token after successful login."""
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
    return jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALGORITHM)


def user_from_token(token: str):
    """Verify signature, issuer, audience and expiry, then load active user."""
    if not isinstance(token, str) or not token:
        return None
    try:
        claims = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            audience=JWT_AUDIENCE,
            issuer=JWT_ISSUER,
            options={"require": ["sub", "exp", "iat", "nbf", "iss", "aud"]},
            leeway=5,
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
            "SELECT id, username FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return {"id": row[0], "username": row[1]} if row else None


def _assert_owner(user_id: str, thread_id: str):
    with _account_connection() as db:
        row = db.execute(
            "SELECT 1 FROM user_threads WHERE user_id = ? AND thread_id = ?",
            (user_id, thread_id),
        ).fetchone()
    if row is None:
        raise PermissionError("Conversation not found or access denied.")


llm = ChatGroq(model="openai/gpt-oss-120b")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    return {"messages": [llm.invoke(state["messages"])]}


# The LangGraph saver uses its own SQLite connection to preserve existing data.
conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)
_chatbot = graph.compile(checkpointer=checkpointer)


def create_conversation(user_id: str) -> str:
    if not get_user(user_id):
        raise PermissionError("Please log in again.")
    thread_id = str(uuid.uuid4())
    with _account_connection() as db:
        db.execute(
            "INSERT INTO user_threads(thread_id, user_id) VALUES (?, ?)",
            (thread_id, user_id),
        )
    return thread_id


def load_conversation(user_id: str, thread_id: str):
    _assert_owner(user_id, thread_id)
    config = {"configurable": {"thread_id": thread_id}}
    with _db_lock:
        state = _chatbot.get_state(config)
    return state.values.get("messages", [])


def get_thread_title(user_id: str, thread_id: str):
    for msg in load_conversation(user_id, thread_id):
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            title = " ".join(msg.content.split())
            return (
                (title[:35].rstrip() + "...")
                if len(title) > 35
                else (title or "New Chat")
            )
    return "New Chat"


def retrieve_all_threads(user_id: str):
    if not get_user(user_id):
        raise PermissionError("Please log in again.")
    with _account_connection() as db:
        rows = db.execute(
            "SELECT thread_id FROM user_threads WHERE user_id = ? "
            "ORDER BY updated_at DESC, created_at DESC",
            (user_id,),
        ).fetchall()
    # Hide empty threads (but they are still owned and can be used).
    return [
        thread_id
        for (thread_id,) in rows
        if any(
            isinstance(msg, HumanMessage)
            for msg in load_conversation(user_id, thread_id)
        )
    ]


def stream_conversation(user_id: str, thread_id: str, user_text: str):
    """Authorization is checked before running the graph or retrieving tokens."""
    _assert_owner(user_id, thread_id)
    config = {"configurable": {"thread_id": thread_id}}
    # This generator runs only in Streamlit's current script session.
    # Do not use this synchronous SQLite saver for high-concurrency production.
    with _db_lock:
        for chunk, metadata in _chatbot.stream(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") == "chat_node":
                yield chunk
        with _account_connection() as db:
            db.execute(
                "UPDATE user_threads SET updated_at = CURRENT_TIMESTAMP "
                "WHERE user_id = ? AND thread_id = ?",
                (user_id, thread_id),
            )


def delete_conversation(user_id: str, thread_id: str):
    _assert_owner(user_id, thread_id)
    with _db_lock:
        checkpointer.delete_thread(thread_id)
        with _account_connection() as db:
            db.execute(
                "DELETE FROM user_threads WHERE user_id = ? AND thread_id = ?",
                (user_id, thread_id),
            )
