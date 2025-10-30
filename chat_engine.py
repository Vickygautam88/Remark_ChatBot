"""
Chat Engine (Runnable Version with Persistent Memory)
------------------------------------------------------
- Uses LangChain Runnables for RAG pipeline
- Combines retriever + prompt + memory + LLM
- Supports Employee (1) and Employer (2) roles
- ✅ Memory now persists across chat turns (API/CLI friendly)
"""

import os
import traceback
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain.memory import ConversationSummaryBufferMemory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI
from rag_pipeline import get_retriever


# =============================
# ENV + LLM Initialization
# =============================
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ Missing GOOGLE_API_KEY in .env file")

print("[🤖] Initializing Google Generative AI model...")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.7,
    max_output_tokens=800,
)

print("✅ Model initialized successfully.")


# =============================
# Memory Setup (GLOBAL)
# =============================
def get_user_memory():
    """Creates in-memory conversation memory with a 200-word summary limit."""
    message_history = ChatMessageHistory()

    summary_prompt = (
        "Summarize the previous conversation in no more than 200 words. "
        "Focus only on key topics, questions, and answers — skip greetings or fluff."
    )

    memory = ConversationSummaryBufferMemory(
        llm=llm,
        memory_key="chat_history",
        input_key="question",
        return_messages=True,
        max_token_limit=1000,
        chat_memory=message_history,
        summary_message_template=summary_prompt,
    )

    return memory


# ✅ Global dictionary to store memory per user type
USER_MEMORY = {
    "1": get_user_memory(),  # Employee
    "2": get_user_memory()   # Employer
}


# =============================
# Prompts
# =============================
EMPLOYEE_PROMPT = PromptTemplate.from_template("""
You are **Remy**, a helpful assistant for **employees (job seekers)**.

Chat Summary:
{chat_history}

Relevant Context (from documents):
{context}

User Question:
{question}
- The AI JD Generator is an employer-only feature. If a candidate asks about this tool, politely inform them it is for employers and guide them to candidate features instead.
- Provide a clear, practical, and helpful answer using the context above.
Avoid speculation or irrelevant details.
""")

EMPLOYER_PROMPT = PromptTemplate.from_template("""
You are **Remy**, an intelligent assistant for **employers / HR professionals**.

Chat Summary:
{chat_history}

Relevant Context (from company or job data):
{context}

User Question:
{question}
- If an employer asks about AI Bio Generator, AI Resume Builder, AI Mock Interview, AI Interview Practice, or AI Profile Pilot, briefly explain that each tool is designed to help candidates improve their profile and interview readiness,
then politely clarify it is a candidate-only feature and redirect them to employer tools like AI JD Generator, job posting, and candidate search.
- Respond in a professional and structured manner with relevant HR insight.
Keep your answer concise, factual, and clear.
""")


# =============================
# Chat Function
# =============================
def chat_with_user(user_message: str, user_type: str = "1"):
    """
    Handles user input and returns the AI's answer.
    Supports Employee (1) and Employer (2).
    Memory now persists for the session (API/CLI compatible).
    """
    try:
        # ✅ Reuse the same memory per user type
        memory = USER_MEMORY[user_type]

        retriever = get_retriever("employee" if user_type == "1" else "employer")
        prompt = EMPLOYEE_PROMPT if user_type == "1" else EMPLOYER_PROMPT

        # Build RAG pipeline (with memory context)
        rag_chain = (
            RunnableParallel({
                "context": retriever,
                "question": RunnablePassthrough(),
                "chat_history": lambda x: memory.load_memory_variables({}).get("chat_history", "")
            })
            | prompt
            | llm
        )

        # Run the model
        response = rag_chain.invoke(user_message)
        answer = response.content if hasattr(response, "content") else str(response)

        # ✅ Update memory (persisting chat)
        memory.chat_memory.add_user_message(user_message)
        memory.chat_memory.add_ai_message(answer)

        print(f"[🗣️] User: {user_message}\n[🤖] Answer: {answer[:100]}...")
        return answer

    except Exception as e:
        print("❌ Error in chat_with_user:", e)
        print(traceback.format_exc())
        return "Sorry, I ran into an issue while processing your question."
