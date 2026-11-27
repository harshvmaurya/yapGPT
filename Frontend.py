import html
import uuid

import streamlit as st
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
)

from Backend import (
    chatbot,
    retrieve_all_threads,
    get_thread_title,
    load_conversation,
    delete_conversation,
)


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="yapGPT",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ==========================================
# NEO-BRUTALIST CSS - CREAM BACKGROUND
# ==========================================

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');

:root {
    --cream: #FFF3DC;
    --yellow: #FFDE59;
    --pink: #FF90C2;
    --blue: #A6D6FF;
    --green: #B9EFA5;
    --white: #FFFFFF;
    --black: #171717;
}

/* GLOBAL */

html, body {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--cream);
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background-color: var(--cream) !important;
    color: var(--black);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 880px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    color: var(--black);
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: var(--yellow);
    border-right: 3px solid var(--black);
}

[data-testid="stSidebar"] button {
    border: 2px solid var(--black) !important;
    border-radius: 0 !important;
    min-height: 42px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    box-shadow: 3px 3px 0 var(--black);
    transition: none;
}

[data-testid="stSidebar"] button:hover {
    box-shadow: 1px 1px 0 var(--black);
    transform: translate(2px, 2px);
}

[data-testid="stSidebar"] button[kind="primary"] {
    background: var(--pink);
    color: var(--black);
}

[data-testid="stSidebar"] button[kind="secondary"] {
    background: var(--white);
    color: var(--black);
}

[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background: var(--green);
    color: var(--black);
}

/* BRAND */

.brand-box {
    background: var(--white);
    border: 3px solid var(--black);
    padding: 18px;
    box-shadow: 5px 5px 0 var(--black);
    margin: 8px 5px 28px 0;
}

.brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 34px;
    letter-spacing: -2px;
    color: var(--black);
}

.brand-subtitle {
    color: var(--black);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}

.sidebar-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    color: var(--black);
    margin: 26px 0 14px;
}

.sidebar-footer {
    color: var(--black);
    font-size: 11px;
    font-weight: 700;
    line-height: 2.2;
}

/* HEADER */

.chat-header {
    background: var(--blue);
    border: 3px solid var(--black);
    padding: 17px 20px;
    box-shadow: 5px 5px 0 var(--black);
    margin-bottom: 30px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}

.chat-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: var(--black);
    overflow-wrap: anywhere;
}

.chat-status {
    background: var(--green);
    border: 2px solid var(--black);
    color: var(--black);
    font-size: 10px;
    font-weight: 800;
    padding: 6px 10px;
    white-space: nowrap;
}

/* WELCOME SCREEN */

.welcome {
    background: var(--pink);
    border: 3px solid var(--black);
    box-shadow: 8px 8px 0 var(--black);
    padding: 42px 28px;
    margin-top: 6vh;
}

.welcome-label {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 24px;
    color: var(--black);
}

.welcome-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: clamp(35px, 6vw, 60px);
    letter-spacing: -2.5px;
    line-height: 1.15;
    color: var(--black);
    margin-bottom: 28px;
}

.welcome-highlight {
    display: inline-block;
    background: var(--yellow);
    color: var(--black);
    border: 3px solid var(--black);
    padding: 3px 12px;
    transform: rotate(-2deg);
}

.welcome-desc {
    color: var(--black);
    font-size: 15px;
    font-weight: 600;
    line-height: 1.8;
}

/* BUTTONS */

[data-testid="stMain"] .stButton button {
    background: var(--yellow);
    border: 2px solid var(--black);
    border-radius: 0;
    color: var(--black);
    box-shadow: 4px 4px 0 var(--black);
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    min-height: 48px;
    transition: none;
}

[data-testid="stMain"] .stButton button:hover {
    background: var(--green);
    color: var(--black);
    border-color: var(--black);
    box-shadow: 2px 2px 0 var(--black);
    transform: translate(2px, 2px);
}

/* CHAT MESSAGES */

[data-testid="stChatMessage"] {
    background: var(--white);
    border: 2px solid var(--black);
    border-radius: 0;
    box-shadow: 4px 4px 0 var(--black);
    padding: 16px;
    margin-bottom: 18px;
}

[data-testid="stChatMessage"]:has(
    [data-testid="stChatMessageAvatarUser"]
) {
    background: #EAF5FF;
    border-left: 5px solid #5797DA;
}

[data-testid="stChatMessage"]:has(
    [data-testid="stChatMessageAvatarAssistant"]
) {
    border-left: 5px solid #E9B800;
}

[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    border-radius: 0;
    border: 2px solid var(--black);
}

[data-testid="stChatMessageContent"] p {
    font-size: 14px;
    line-height: 1.85;
}

[data-testid="stChatMessageContent"] pre {
    background: #F1F1ED;
    border: 2px solid var(--black);
    border-radius: 0;
}

/* CHAT INPUT */

[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background-color: var(--cream) !important;
}

[data-testid="stChatInput"] {
    background: var(--white);
    border: 3px solid var(--black);
    border-radius: 0;
    box-shadow: 5px 5px 0 var(--black);
}

[data-testid="stChatInput"]:focus-within {
    box-shadow: 5px 5px 0 var(--pink);
}

[data-testid="stChatInput"] textarea {
    font-family: 'DM Sans', sans-serif;
    color: var(--black);
}

/* DELETE WARNING */

.delete-warning {
    background: #FFB7C5;
    border: 3px solid var(--black);
    box-shadow: 4px 4px 0 var(--black);
    padding: 14px;
    margin: 20px 0 12px;
    color: var(--black);
    font-size: 12px;
    font-weight: 700;
    line-height: 1.8;
}

/* MOBILE */

@media (max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 6rem;
    }

    .welcome {
        padding: 30px 17px;
        margin-top: 3vh;
    }

    .welcome-title {
        letter-spacing: -1.5px;
    }

    .chat-status {
        display: none;
    }
}
</style>
""")


# ==========================================
# CONSTANTS
# ==========================================

USER_AVATAR = "👤"
AI_AVATAR = "🤖"


# ==========================================
# HELPERS
# ==========================================


def generate_thread_id():
    return str(uuid.uuid4())


def get_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def message_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    return str(content)


def convert_messages(messages):
    history = []

    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue

        content = message_text(message.content)

        if content:
            history.append(
                {
                    "role": role,
                    "content": content,
                }
            )

    return history


def load_chat(thread_id):
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = convert_messages(load_conversation(thread_id))
    st.session_state["delete_target"] = None
    st.query_params["thread"] = thread_id


def reset_chat():
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["delete_target"] = None
    st.session_state.pop("pending_prompt", None)
    st.query_params.clear()


def confirm_delete(thread_id):
    try:
        delete_conversation(thread_id)
    except Exception as error:
        st.error(f"Delete failed: {error}")
        return

    st.session_state["delete_target"] = None

    if st.session_state["thread_id"] == thread_id:
        reset_chat()
    elif st.query_params.get("thread") == thread_id:
        st.query_params.clear()

    st.rerun()


# ==========================================
# SESSION INITIALIZATION
# ==========================================

if "delete_target" not in st.session_state:
    st.session_state["delete_target"] = None

if "thread_id" not in st.session_state:
    saved_threads = retrieve_all_threads()
    url_thread = st.query_params.get("thread")

    if url_thread in saved_threads:
        selected = url_thread
    elif saved_threads:
        selected = saved_threads[0]
    else:
        selected = generate_thread_id()

    st.session_state["thread_id"] = selected

if "message_history" not in st.session_state:
    st.session_state["message_history"] = convert_messages(
        load_conversation(st.session_state["thread_id"])
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.html("""
    <div class="brand-box">
        <div class="brand-name">yapGPT.</div>
        <div class="brand-subtitle">
            LOUD IDEAS. SMART ANSWERS.
        </div>
    </div>
    """)

    if st.button(
        "＋ NEW CHAT",
        key="new_chat",
        use_container_width=True,
    ):
        reset_chat()
        st.rerun()

    saved_threads = retrieve_all_threads()

    if saved_threads:
        st.html('<div class="sidebar-label">YOUR CONVERSATIONS</div>')

        for thread_id in saved_threads:
            title = get_thread_title(thread_id)

            col_chat, col_delete = st.columns(
                [5, 1],
                gap="small",
            )

            with col_chat:
                is_active = thread_id == st.session_state["thread_id"]

                if st.button(
                    title,
                    key=f"chat_{thread_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    load_chat(thread_id)
                    st.rerun()

            with col_delete:
                if st.button(
                    "✕",
                    key=f"delete_{thread_id}",
                    use_container_width=True,
                    help="Delete conversation",
                ):
                    st.session_state["delete_target"] = thread_id
                    st.rerun()

    delete_target = st.session_state["delete_target"]

    if delete_target:
        st.html("""
        <div class="delete-warning">
            DELETE CONVERSATION?<br>
            This action cannot be undone.
        </div>
        """)

        st.caption(get_thread_title(delete_target))

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:
            if st.button(
                "DELETE",
                key="confirm_delete",
                use_container_width=True,
            ):
                confirm_delete(delete_target)

        with cancel_col:
            if st.button(
                "CANCEL",
                key="cancel_delete",
                use_container_width=True,
            ):
                st.session_state["delete_target"] = None
                st.rerun()

    st.divider()

    st.html("""
    <div class="sidebar-footer">
        ● SYSTEM ONLINE<br>
        ENGINE: LANGGRAPH + GROQ<br>
        MEMORY: SQLITE<br>
        PROFESSIONALLY TRAINED TO YAP.
    </div>
    """)


# ==========================================
# MAIN HEADER
# ==========================================

is_empty = not st.session_state["message_history"]

current_title = (
    "NEW CONVERSATION" if is_empty else get_thread_title(st.session_state["thread_id"])
)

st.html(f"""
<div class="chat-header">
    <div class="chat-title">
        {html.escape(current_title)}
    </div>
    <div class="chat-status">● ONLINE</div>
</div>
""")


# ==========================================
# WELCOME SCREEN
# ==========================================

if is_empty:
    st.html("""
    <div class="welcome">
        <div class="welcome-label">
            YOUR THINKING SPACE / V2.0
        </div>

        <div class="welcome-title">
            BIG IDEAS.<br>
            <span class="welcome-highlight">
                LOUD THOUGHTS.
            </span>
        </div>

        <p class="welcome-desc">
            Ask anything. Think differently.
            Brainstorm, debug, or just yap.
        </p>
    </div>
    """)

    st.write("")

    suggestions = [
        ("CODE", "Explain an interesting programming concept."),
        ("BRAINSTORM", "Help me brainstorm an AI project idea."),
        ("DEBUG", "Help me debug some Python code."),
    ]

    cols = st.columns(3)

    for i, (label, prompt) in enumerate(suggestions):
        with cols[i]:
            if st.button(
                label,
                key=f"suggestion_{i}",
                use_container_width=True,
            ):
                st.session_state["pending_prompt"] = prompt
                st.rerun()


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state["message_history"]:
    role = message["role"]
    avatar = AI_AVATAR if role == "assistant" else USER_AVATAR

    with st.chat_message(role, avatar=avatar):
        st.markdown(message["content"])


# ==========================================
# CHAT INPUT
# ==========================================

typed_input = st.chat_input("Ask anything...")

pending_prompt = st.session_state.pop(
    "pending_prompt",
    None,
)

user_input = typed_input or pending_prompt


# ==========================================
# PROCESS MESSAGE
# ==========================================

if user_input:
    thread_id = st.session_state["thread_id"]
    config = get_config(thread_id)

    st.session_state["message_history"].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    def stream_response():
        for chunk, metadata in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") != "chat_node":
                continue

            if not isinstance(chunk, AIMessageChunk):
                continue

            content = message_text(chunk.content)

            if content:
                yield content

    with st.chat_message("assistant", avatar=AI_AVATAR):
        try:
            st.write_stream(stream_response())
        except Exception as error:
            st.error(f"Response failed: {error}")
            st.session_state["message_history"] = convert_messages(
                load_conversation(thread_id)
            )
            st.stop()

    st.session_state["message_history"] = convert_messages(load_conversation(thread_id))

    st.query_params["thread"] = thread_id
    st.rerun()
