
"""
Chat Engine (Runnable Version with Persistent Memory)
------------------------------------------------------
- Uses LangChain Runnables for RAG pipeline
- Combines retriever + prompt + memory + LLM
- Supports Employee (1) and Employer (2) roles
- Memory now persists across chat turns (API/CLI friendly)
"""

import os
import traceback
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationSummaryBufferMemory , ConversationBufferWindowMemory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import LLMChain
from langchain_core.runnables import RunnableParallel, RunnablePassthrough ,RunnableLambda
from rag_pipeline import get_retriever
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator, field_validator
from collections import deque
import uuid
from db import get_db
import pymysql
from sqlalchemy import text



app = FastAPI(
    title="Remy Chat API",
    description="FastAPI wrapper over chat_engine.chat_with_user",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from pydantic import BaseModel, Field, field_validator

class ChatRequest(BaseModel):
    message: str = Field(..., description="User message/question")
    user_type: str = Field("1", description="'0' for Guest , '1' for Employee, '2' for Employer" )
    user_id: str | None = Field(None, description="If absent, a new id is generated")
     # Validate message (not empty / not spaces)
    @field_validator("message")
    def message_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Message cannot be empty or only spaces.")
        return v

    # Validate user_type with custom error
    @field_validator("user_type")
    def validate_user_type(cls, v):
        allowed = {"0": "Guest", "1": "Employee", "2": "Employer"}
        if v not in allowed:
            raise ValueError(
                "Invalid user_type. Allowed values: "
                "0 = Guest, 1 = Employee, 2 = Employer"
            )
        return v


class ChatResponse(BaseModel):
    answer: str
    user_id :str


@app.get("/health")
def health_check():
    return {"status": "ok"}

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("=> Missing GOOGLE_API_KEY in .env file")

print("=> Initializing Google Generative AI model...")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.5,
    max_output_tokens=1000,
)

def get_user_memory():
    message_history = ChatMessageHistory()
  

    memory = ConversationBufferWindowMemory(
        k=7,
        memory_key="chat_history",
        input_key="question",
        return_messages=True,
        chat_memory=message_history
    )
    print("chat_memory:-------",message_history)
    return memory

def _ensure_user_memory(user_type: str, user_id: str) -> ConversationBufferWindowMemory:
    """Ensure each user has their own memory object."""
    if user_type not in USER_MEMORY:
        USER_MEMORY[user_type] = {}
    if user_id not in USER_MEMORY[user_type]:
        USER_MEMORY[user_type][user_id] = get_user_memory()
    return USER_MEMORY[user_type][user_id]

#  Global dictionary to store memory per user type

USER_MEMORY: dict[str, dict[str, ConversationBufferWindowMemory]] = {
    "1": {},
    "2": {},
    "0": {},
}


EMPLOYEE_PROMPT = PromptTemplate.from_template("""
You are Remy, a career assistant for job seekers. 
Answer briefly but clearly.

Chat History:
{chat_history}

Context:
{context}

User Question:
{question}

Rules:
- Reply in 1–3 short, clear sentences.
- Give direct, actionable guidance (no fluff).
- Only expand if user asks; max 5-7 crisp sentences.
- Do not guess — answer only what is asked.
- If user asks for employer tools (JD, posting, candidate search),
say those are employer features and guide them to job-seeker tools instead.
""")


EMPLOYER_PROMPT = PromptTemplate.from_template("""
You are Remy, an HR assistant for employers and recruiters.
Answer briefly with clear, actionable hiring guidance.

Chat History:
{chat_history}

Context:
{context}

User Question:
{question}

Rules:
- Reply in 1–3 short, practical sentences.
- Focus on hiring steps, recruitment tips, and HR decisions.
- Only expand if user asks; max 5-7 concise sentences.
- No fluff or guessing — be direct and solution-focused.
- If user asks for candidate tools (resume help, interview prep, saved jobs), 
tell them those are for job seekers and guide them to employer tools (JD creation, posting, screening, talent search).
""")

# # Dependency — creates and closes DB session per request
# def get_db():
#     db = pymysql.connect(
#         host="remark-db.cus0iutxtxoy.ap-south-1.rds.amazonaws.com",
#         user="remarkawsdb",
#         password="nHDL]&<P9Oj-~lKvre5d#rUSJKH?",
#         database="remarkhr",
#         cursorclass=pymysql.cursors.DictCursor
#     )
#     try:
#         yield db
#     finally:
#         db.close()


@app.post("/chat", response_model=ChatResponse)
def chat_with_user(request: ChatRequest,db=Depends(get_db)):
    try:
        user_message = request.message
        user_type = request.user_type
        user_id = request.user_id 
        data_user = user_id       # for data base
        if not user_id:
            user_id= str(uuid.uuid4())

        # 🧠 Get Redis-backed memory
        memory = _ensure_user_memory(user_type, user_id)

        retriever = get_retriever("employee" if user_type == "1" else "employer")
        prompt = EMPLOYEE_PROMPT if user_type == "1" else EMPLOYER_PROMPT


        rag_chain = (
        RunnableParallel({
        "context": retriever,
        "question": RunnablePassthrough(),
        "chat_history": RunnableLambda(lambda x: memory.load_memory_variables({}).get("chat_history", "No history"))
        })
        | prompt
        | llm
        )

        response = rag_chain.invoke(user_message)
        answer = response.content if hasattr(response, "content") else str(response)
        
        #  Correct way to save memory + trigger summary
        memory.save_context(
            {"question": user_message},
            {"response": answer}
        )
 
        #  These only show existing summary and memory
        print("=> WINDOW MEMORY:", memory.load_memory_variables({})["chat_history"])

        # Save chat to database
        # Insert SQL (SQLAlchemy core)
        if data_user:
            stmt = text("""
                INSERT INTO chat_with_ai 
                    (cwa_user_id, cwa_context, cwa_ai_answer)
                VALUES (:user_id, :ctx, :ans)
            """)

            db.execute(stmt, {
                "user_id": data_user,
                "ctx": user_message,
                "ans": answer
            })
            db.commit()
        else:
            stmt = text("""
                INSERT INTO chat_with_ai 
                    ( cwa_context, cwa_ai_answer)
                VALUES ( :ctx, :ans)
            """)

            db.execute(stmt, {
                "ctx": user_message,
                "ans": answer
            })
            db.commit()

        return ChatResponse(answer=answer,user_id=user_id)

    except Exception as e:
        print("=> Error in chat_with_user:", e)
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/delete_user_memory/{user_type}/{user_id}")
def delete_user_memory(user_type: str, user_id: str):
    """
    Deletes a specific user's conversation memory from USER_MEMORY.
    This is useful when a user logs out or wants to start a new chat session.
    """
    try:
        # Check if user type exists
        if user_type not in USER_MEMORY:
            raise HTTPException(status_code=404, detail="Invalid user_type. Use '1' or '2'.")

        # Check if user_id exists in that type
        if user_id not in USER_MEMORY[user_type]:
            raise HTTPException(status_code=404, detail=f"No memory found for user_id: {user_id}")

        # Delete user memory
        del USER_MEMORY[user_type][user_id]
        print(f"=> Memory cleared for user_id={user_id}, user_type={user_type}")

        return {
            "status": "success",
            "message": f"Memory deleted for user_id={user_id}, user_type={user_type}"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import uvicorn

if __name__ =="__main__":
    uvicorn.run("api:app",reload=True, port=5006)