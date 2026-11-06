"""
SQLAlchemy ORM Models for AI-Enhanced Student Management System
Author: Thrithiya
"""

from datetime import datetime, date
from sqlalchemy import Column, Integer, String, Float, Text, Date, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(150), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(30), nullable=False, default="Teacher")  # Admin, Teacher, Student
    created_at = Column(DateTime, default=datetime.utcnow)


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    student_code = Column(String(30), unique=True, index=True, nullable=False)
    full_name = Column(String(120), nullable=False)
    email = Column(String(150), unique=True, index=True, nullable=False)
    grade_level = Column(String(30), nullable=False, default="Grade 10")
    stream = Column(String(60), nullable=False, default="Computer Science")

    # Attendance Fields
    attendance_percentage = Column(Float, nullable=False, default=85.0)
    total_classes = Column(Integer, nullable=False, default=100)
    attended_classes = Column(Integer, nullable=False, default=85)

    # Academic Marks & Indicators
    exam_marks = Column(Float, nullable=False, default=75.0)
    assignment_score = Column(Float, nullable=False, default=78.0)
    study_hours_per_week = Column(Float, nullable=False, default=12.0)
    previous_gpa = Column(Float, nullable=False, default=3.2)

    # Machine Learning & GenAI Outputs
    predicted_category = Column(String(50), nullable=True)
    prediction_confidence = Column(Float, nullable=True)
    latest_ai_report = Column(Text, nullable=True)

    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)

    attendance_logs = relationship(
        "AttendanceLog", back_populates="student", cascade="all, delete-orphan"
    )
    ai_reports = relationship(
        "AIReport", back_populates="student", cascade="all, delete-orphan"
    )


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    attendance_date = Column(Date, nullable=False, default=date.today)
    status = Column(String(20), nullable=False, default="Present")  # Present, Absent, Late
    remarks = Column(String(255), nullable=True)
    recorded_at = Column(DateTime, default=datetime.utcnow)

    student = relationship("Student", back_populates="attendance_logs")


class AIReport(Base):
    __tablename__ = "ai_reports"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    predicted_category = Column(String(50), nullable=False)
    report_content = Column(Text, nullable=False)
    llm_model = Column(String(80), nullable=False, default="llama-3.3-70b-versatile")
    generated_at = Column(DateTime, default=datetime.utcnow)

    student = relationship("Student", back_populates="ai_reports")
