from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

DATABASE_URL = (
    "mysql+pymysql://remarkawsdb:"
    "nHDL]&<P9Oj-~lKvre5d#rUSJKH?"
    "@remark-db.cus0iutxtxoy.ap-south-1.rds.amazonaws.com:3306/remarkhr"
)


# Create Engine With Connection Pool
engine = create_engine(
    DATABASE_URL,
    pool_size=10,             # keep 10 DB connections ready
    max_overflow=20,          # allow 20 extra during spike
    pool_recycle=1800,        # refresh connection every 30 mins
    pool_pre_ping=True,       # auto-check connections (fixes MySQL timeout)
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
