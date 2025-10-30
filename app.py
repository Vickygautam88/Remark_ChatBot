# app.py
"""
Remy Chatbot UI (Streamlit)
----------------------------------
- Supports Employee & Employer roles
- Chat-like interface using Streamlit
- Integrates with chat_engine.py (Runnable RAG chain)
"""

import streamlit as st
from chat_engine import chat_with_user

# ==============================
# Streamlit Page Setup
# ==============================
st.set_page_config(
    page_title="Remy Chatbot 🤖",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title("💬 Remy Chatbot")
st.caption("Your AI-powered assistant for employees and employers")

# ==============================
# Sidebar Configuration
# ==============================
st.sidebar.header("⚙️ Settings")

user_type = st.sidebar.radio(
    "Select user type:",
    options=["👨‍💼 Employee", "🏢 Employer"],
    index=0,
    help="Choose who you are to get context-specific responses."
)

user_type_code = "1" if "Employee" in user_type else "2"

# Optional: Model display (static info)
st.sidebar.markdown("---")
st.sidebar.info("💡 Powered by Gemini 2.0 Flash + FAISS RAG")

# ==============================
# Session State Initialization
# ==============================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_type_code" not in st.session_state:
    st.session_state.user_type_code = user_type_code

# If user switches role, clear chat
if st.session_state.user_type_code != user_type_code:
    st.session_state.messages = []
    st.session_state.user_type_code = user_type_code
    st.toast("🔄 User type switched. Chat history cleared.")

# ==============================
# Display Previous Messages
# ==============================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ==============================
# Chat Input Area
# ==============================
prompt = st.chat_input("Ask me anything about your job, company, or hiring process...")

if prompt:
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate bot response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            try:
                response = chat_with_user(prompt, user_type=st.session_state.user_type_code)
            except Exception as e:
                st.error("⚠️ Sorry, something went wrong while processing your query.")
                response = f"Error: {e}"
            st.markdown(response)

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": response})

# ==============================
# Footer
# ==============================
st.markdown(
    """
    <hr style="border: 1px solid #ddd;">
    <div style="text-align: center; font-size: 0.9em; color: gray;">
        🤖 Built with ❤️ using LangChain, Streamlit, and Google Gemini.<br>
        <a href="https://streamlit.io" target="_blank">Streamlit Docs</a> |
        <a href="https://langchain.dev" target="_blank">LangChain</a>
    </div>
    """,
    unsafe_allow_html=True
)
