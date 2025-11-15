from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# SQLite database file (will be created automatically if not exists)
DATABASE_URL = "sqlite:///./chat_history.db"

# Create engine
engine = create_engine(
    DATABASE_URL, connect_args={"check_same_thread": False}  # for SQLite
)

# Session local class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for ORM models
Base = declarative_base()
