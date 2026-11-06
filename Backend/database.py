"""
Project: AI-Enhanced Student Management Application for School
"""

import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base

load_dotenv()

# Primary MySQL Configuration (configured via .env)
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "root")
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_DB = os.getenv("MYSQL_DB", "student_management_db")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SQLITE_FALLBACK_URL = f"sqlite:///{os.path.join(BASE_DIR, 'student_management_local.db')}"


def create_db_engine():
    """
    Attempts to connect to MySQL (and creates the database if needed).
    If MySQL server is not reachable locally, falls back gracefully to SQLite
    when ALLOW_SQLITE_FALLBACK=true so the application works out-of-the-box.
    """
    allow_fallback = os.getenv("ALLOW_SQLITE_FALLBACK", "true").lower() == "true"

    if DATABASE_URL.startswith("mysql"):
        try:
            # First ensure the MySQL database exists
            root_url = f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/"
            temp_engine = create_engine(root_url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
            with temp_engine.connect() as conn:
                conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {MYSQL_DB} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"))
                conn.commit()
            temp_engine.dispose()

            engine = create_engine(DATABASE_URL, pool_pre_ping=True)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            print(f"[Database] Connected successfully to MySQL: {MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}")
            return engine, "MySQL"
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"Failed to connect to MySQL at {DATABASE_URL}: {exc}") from exc
            print(f"[Database] MySQL server not reachable ({exc}). Using local SQLite database fallback for immediate testing.")
            engine = create_engine(
                SQLITE_FALLBACK_URL, connect_args={"check_same_thread": False}
            )
            return engine, "SQLite (Fallback — configure MySQL in .env)"
    else:
        engine = create_engine(
            DATABASE_URL,
            connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {},
        )
        return engine, "Custom Database"


engine, ACTIVE_DB_BACKEND = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a SQLAlchemy database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
