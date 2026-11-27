"""yapGPT: neo-brutalist Streamlit interface with login and isolated chats."""

import html

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from Backend import (
    authenticate_user,
    create_conversation,
    delete_conversation,
    get_thread_title,
    get_user,
    issue_access_token,
    user_from_token,
    load_conversation,
    register_user,
    retrieve_all_threads,
    stream_conversation,
)

st.set_page_config(page_title="yapGPT", page_icon="💬", layout="centered")

# CSS is static HTML, never user-generated content.
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');
:root { --cream:#FFF3DC; --yellow:#FFDE59; --pink:#FF90C2;
        --blue:#A6D6FF; --green:#B9EFA5; --black:#171717; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background:var(--cream); color:var(--black);
}
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:880px; padding-top:2rem; padding-bottom:7rem; }
h1,h2,h3 {font-family:'Space Grotesk',sans-serif; color:var(--black);}
[data-testid="stSidebar"] {background:var(--yellow); border-right:3px solid var(--black);}
[data-testid="stSidebar"] button, [data-testid="stMain"] .stButton button,
[data-testid="stMain"] [data-testid="stFormSubmitButton"] button {
    border:2px solid var(--black)!important; border-radius:0!important;
    box-shadow:3px 3px 0 var(--black); font-weight:700;
    font-family:'Space Grotesk',sans-serif;
}
[data-testid="stSidebar"] button[kind="primary"] {background:var(--pink); color:var(--black);}
[data-testid="stSidebar"] button[kind="secondary"] {background:#FFFFFF; color:var(--black);}
[data-testid="stMain"] .stButton button {background:var(--yellow); color:var(--black);}
[data-testid="stMain"] .stButton button:hover {background:var(--green); color:var(--black);}
.brand-box {background:#FFFFFF;border:3px solid var(--black);padding:17px;
            box-shadow:5px 5px 0 var(--black);margin:10px 5px 24px 0;}
.brand-name {font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:33px;
             letter-spacing:-2px;color:var(--black);}
.brand-subtitle {font-size:11px;letter-spacing:1px;font-weight:700;color:var(--black);}
.section-label {font-size:11px;font-weight:800;letter-spacing:1px;margin:22px 0 12px;color:var(--black);}
.chat-header {background:var(--blue);border:3px solid var(--black);padding:16px 19px;
              box-shadow:5px 5px 0 var(--black);margin-bottom:27px;
              font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:16px;
              color:var(--black);overflow-wrap:anywhere;}
.welcome {background:var(--pink);border:3px solid var(--black);padding:38px 27px;
          box-shadow:7px 7px 0 var(--black);margin:6vh 0 26px;}
.welcome h1 {font-size:clamp(34px,6vw,59px);letter-spacing:-2px;line-height:1.15;margin:12px 0 20px;}
.welcome .highlight {background:var(--yellow);border:3px solid var(--black);padding:3px 10px;
                     display:inline-block;transform:rotate(-2deg);}
.welcome p {font-size:15px;color:var(--black);font-weight:600;}
[data-testid="stChatMessage"] {background:#FFFFFF;border:2px solid var(--black);
    border-radius:0;box-shadow:4px 4px 0 var(--black);padding:15px;margin-bottom:17px;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:#EAF5FF;}
[data-testid="stChatMessageAvatarUser"],[data-testid="stChatMessageAvatarAssistant"] {
    border-radius:0;border:2px solid var(--black);}
[data-testid="stChatInput"] {background:#FFFFFF;border:3px solid var(--black);
    border-radius:0;box-shadow:5px 5px 0 var(--black);}
[data-testid="stBottom"],[data-testid="stBottom"] > div {background:var(--cream);}
.warning {background:#FFC0CF;border:3px solid var(--black);padding:13px;
          color:var(--black);font-weight:700;}
@media(max-width:768px){.block-container{padding:1rem 1rem 6rem;}.welcome{padding:24px 17px;}}

/* ============================================
   AUTH / REGISTRATION — NEO-BRUTALIST
============================================ */
.auth-hero {
    background: var(--pink);
    border: 3px solid var(--black);
    box-shadow: 8px 8px 0 var(--black);
    padding: 38px 30px;
    margin: 3vh 8px 34px 0;
}
.auth-sticker {
    display: inline-block;
    background: var(--yellow);
    border: 2px solid var(--black);
    color: var(--black);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .05em;
    padding: 9px 12px;
}
.auth-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(37px, 7vw, 68px);
    font-weight: 700;
    line-height: 1.05;
    letter-spacing: -0.055em;
    margin: 24px 0 19px;
    color: var(--black);
}
.auth-title span {
    display: inline-block;
    background: var(--yellow);
    border: 3px solid var(--black);
    padding: 2px 12px;
    transform: rotate(-2deg);
}
.auth-copy { font-size: 14px; line-height: 1.7; color: var(--black); font-weight: 700; }
.auth-section { font-family: 'Space Grotesk',sans-serif; color:var(--black);
    font-size:13px; font-weight:800; margin:20px 0 12px; }
[data-testid="stMain"] [data-testid="stForm"] {
    background: #FFFFFF;
    border: 3px solid var(--black);
    border-radius: 0;
    box-shadow: 5px 5px 0 var(--black);
    padding: 19px;
}
[data-testid="stMain"] [data-testid="stTextInput"] input {
    border: 2px solid var(--black);
    border-radius: 0;
    background: #FFFDF7;
    color: var(--black);
}
[data-testid="stMain"] [data-testid="stFormSubmitButton"] button {
    background: var(--yellow);
    color: var(--black);
    min-height: 44px;
}
[data-testid="stMain"] [data-testid="stFormSubmitButton"] button:hover {
    background: var(--green);
    color: var(--black);
}
[data-testid="stTabs"] [role="tab"] { font-weight:800; font-family:'Space Grotesk',sans-serif; }

</style>
""")


def plain_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def display_messages(messages):
    result = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue
        text = plain_text(message.content)
        if text:
            result.append({"role": role, "content": text})
    return result


def open_chat(thread_id):
    user_id = st.session_state.user["id"]
    st.session_state.thread_id = thread_id
    st.session_state.message_history = display_messages(
        load_conversation(user_id, thread_id)
    )
    st.session_state.delete_target = None
    st.query_params["thread"] = thread_id


def new_chat():
    st.session_state.thread_id = None
    st.session_state.message_history = []
    st.session_state.delete_target = None
    st.query_params.clear()


def do_logout():
    for key in (
        "access_token",
        "user",
        "thread_id",
        "message_history",
        "delete_target",
        "pending_prompt",
    ):
        st.session_state.pop(key, None)
    st.query_params.clear()
    st.rerun()


# ============================================
# LOGIN / REGISTRATION
# ============================================

# Validate the signed token on every Streamlit rerun.
# The token is kept in server-side Streamlit session state, never in the URL.
token = st.session_state.get("access_token")
current_user = user_from_token(token) if token else None

if current_user is None:
    # Clear stale authenticated state, including expired JWTs.
    for key in (
        "access_token",
        "user",
        "thread_id",
        "message_history",
        "delete_target",
        "pending_prompt",
    ):
        st.session_state.pop(key, None)
    st.query_params.clear()

    st.html("""
    <div class="auth-hero">
        <div class="auth-sticker">PRIVATE BY DESIGN &nbsp; ✦ &nbsp; JWT AUTH</div>
        <h1 class="auth-title">WELCOME TO<br><span>yapGPT.</span></h1>
        <p class="auth-copy">BIG IDEAS. LOUD THOUGHTS.<br>YOUR CHATS. YOUR SPACE.</p>
    </div>
    """)
    login_tab, signup_tab = st.tabs(["LOG IN", "CREATE ACCOUNT"])

    with login_tab:
        st.html('<div class="auth-section">// WELCOME BACK</div>')
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            login_clicked = st.form_submit_button("LOG IN →", use_container_width=True)
        if login_clicked:
            user = authenticate_user(username, password)
            if user is None:
                st.error("Incorrect username or password, or too many attempts. Try again later.")
            else:
                st.session_state.access_token = issue_access_token(user)
                st.query_params.clear()
                st.rerun()

    with signup_tab:
        st.html('<div class="auth-section">// JOIN THE CONVERSATION</div>')
        with st.form("signup_form", clear_on_submit=False):
            new_username = st.text_input(
                "Choose username (3–24 characters)", key="register_username"
            )
            new_password = st.text_input(
                "Create password (12+ characters)",
                type="password",
                key="register_password",
            )
            confirm_password = st.text_input(
                "Confirm password", type="password", key="register_confirm"
            )
            signup_clicked = st.form_submit_button(
                "CREATE ACCOUNT →", use_container_width=True
            )
        if signup_clicked:
            if new_password != confirm_password:
                st.error("Passwords don't match.")
            else:
                try:
                    user_id = register_user(new_username, new_password)
                    user = get_user(user_id)
                    st.session_state.access_token = issue_access_token(user)
                    st.query_params.clear()
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    st.caption(
        "Use a unique password of at least 12 characters."
    )
    st.stop()

# Reverified identity from signed JWT; never trust a user ID supplied by the browser.
st.session_state.user = current_user


# ============================================
# USER-SCOPED CHAT SESSION
# ============================================

user_id = st.session_state.user["id"]
if "delete_target" not in st.session_state:
    st.session_state.delete_target = None

if "thread_id" not in st.session_state:
    owned = retrieve_all_threads(user_id)
    requested = st.query_params.get("thread")
    if requested in owned:
        selected = requested
    elif owned:
        selected = owned[0]
    else:
        selected = None
    st.session_state.thread_id = selected

if "message_history" not in st.session_state:
    st.session_state.message_history = (
        display_messages(load_conversation(user_id, st.session_state.thread_id))
        if st.session_state.thread_id else []
    )


# ============================================
# SIDEBAR / DELETE
# ============================================

with st.sidebar:
    st.html("""
    <div class="brand-box"><div class="brand-name">yapGPT.</div>
    <div class="brand-subtitle">LOUD IDEAS. SMART ANSWERS.</div></div>
    """)
    st.write(f"Signed in as **{st.session_state.user['username']}**")
    if st.button("＋ NEW CHAT", use_container_width=True):
        new_chat()
        st.rerun()

    threads = retrieve_all_threads(user_id)
    if threads:
        st.html('<div class="section-label">YOUR CONVERSATIONS</div>')
        for tid in threads:
            label = get_thread_title(user_id, tid)
            left, right = st.columns([5, 1], gap="small")
            with left:
                if st.button(
                    label,
                    key=f"thread_{tid}",
                    type="primary"
                    if tid == st.session_state.thread_id
                    else "secondary",
                    use_container_width=True,
                ):
                    open_chat(tid)
                    st.rerun()
            with right:
                if st.button("✕", key=f"delete_{tid}", help="Delete chat"):
                    st.session_state.delete_target = tid
                    st.rerun()

    target = st.session_state.delete_target
    if target is not None:
        if target not in threads:
            st.session_state.delete_target = None
        else:
            st.html(
                '<div class="warning">DELETE THIS CHAT? This cannot be undone.</div>'
            )
            st.caption(get_thread_title(user_id, target))
            yes, no = st.columns(2)
            with yes:
                if st.button("DELETE", use_container_width=True):
                    try:
                        delete_conversation(user_id, target)
                    except Exception as exc:
                        st.error(f"Could not delete: {exc}")
                    else:
                        if target == st.session_state.thread_id:
                            new_chat()
                        else:
                            st.session_state.delete_target = None
                        st.rerun()
            with no:
                if st.button("CANCEL", use_container_width=True):
                    st.session_state.delete_target = None
                    st.rerun()

    st.divider()
    if st.button("LOG OUT", use_container_width=True):
        do_logout()
    st.caption("LANGGRAPH + GROQ / SQLITE / PRIVATE CHAT HISTORY")


# ============================================
# CHAT VIEW
# ============================================

is_empty = not st.session_state.message_history
if is_empty:
    title = "NEW CONVERSATION"
else:
    title = get_thread_title(user_id, st.session_state.thread_id)
st.html(f'<div class="chat-header">{html.escape(title)} &nbsp; / &nbsp; yapGPT</div>')

if is_empty:
    st.html("""
    <div class="welcome">
      <div style="font-weight:800;letter-spacing:1px">YOUR PRIVATE THINKING SPACE</div>
      <h1>BIG IDEAS.<br><span class="highlight">LOUD THOUGHTS.</span></h1>
      <p>Code, brainstorm, or just yap. Your chats stay on your own account.</p>
    </div>
    """)
    options = [
        ("CODE", "Explain an interesting programming concept."),
        ("BRAINSTORM", "Help me brainstorm an AI project idea."),
        ("DEBUG", "Help me debug Python code."),
    ]
    cols = st.columns(3)
    for col, (label, prompt) in zip(cols, options):
        with col:
            if st.button(label, use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()

for item in st.session_state.message_history:
    with st.chat_message(
        item["role"], avatar="🤖" if item["role"] == "assistant" else "👤"
    ):
        st.markdown(item["content"])

typed = st.chat_input("Ask anything...")
pending = st.session_state.pop("pending_prompt", None)
user_input = typed or pending

if user_input:
    thread_id = st.session_state.thread_id
    if thread_id is None:
        thread_id = create_conversation(user_id)
        st.session_state.thread_id = thread_id
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    def tokens():
        # The backend verifies ownership before any checkpoint access or stream.
        for chunk in stream_conversation(user_id, thread_id, user_input):
            text = plain_text(chunk.content)
            if text:
                yield text

    with st.chat_message("assistant", avatar="🤖"):
        try:
            st.write_stream(tokens())
        except Exception as exc:
            st.error(f"Response failed: {exc}")
            st.session_state.message_history = display_messages(
                load_conversation(user_id, thread_id)
            )
            st.stop()

    st.session_state.message_history = display_messages(
        load_conversation(user_id, thread_id)
    )
    st.query_params["thread"] = thread_id
    st.rerun()
