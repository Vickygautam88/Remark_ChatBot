from sqlalchemy import Column, Integer, String, Text
from db import Base

class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True)
    user_type = Column(String)
    user_question = Column(Text)
    answer = Column(Text)
