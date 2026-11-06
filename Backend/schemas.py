"""
Pydantic Schemas for Request Validation & API Responses
Author: Thrithiya
"""

from datetime import date, datetime
from typing import Optional, Dict, List
from pydantic import BaseModel, EmailStr, Field


# ============================================================================
# Authentication Schemas
# ============================================================================

class UserRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=4, max_length=100)
    role: str = Field(default="Faculty", pattern="^(Admin|Faculty|Teacher|Student)$")


class UserLoginRequest(BaseModel):
    email: str = Field(..., min_length=3, description="User email address or username")
    password: str
    selected_role: Optional[str] = Field(default=None, description="Selected login role: Admin, Faculty, or Student")


class UserResponse(BaseModel):
    id: int
    full_name: str
    email: str
    role: str
    permissions: Optional[List[str]] = None
    assigned_streams: Optional[List[str]] = None

    class Config:
        from_attributes = True


class LoginResponse(BaseModel):
    status: str
    message: str
    token: str
    user: UserResponse
    student_record: Optional[dict] = None


# ============================================================================
# Student Record, Attendance & Marks Schemas
# ============================================================================

class StudentCreateRequest(BaseModel):
    student_code: Optional[str] = None
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    grade_level: str = Field(default="Grade 10")
    stream: str = Field(default="Computer Science")
    attendance_percentage: float = Field(default=85.0, ge=0.0, le=100.0)
    total_classes: int = Field(default=100, ge=1)
    attended_classes: int = Field(default=85, ge=0)
    exam_marks: float = Field(default=75.0, ge=0.0, le=100.0)
    assignment_score: float = Field(default=78.0, ge=0.0, le=100.0)
    study_hours_per_week: float = Field(default=12.0, ge=0.0, le=60.0)
    previous_gpa: float = Field(default=3.2, ge=0.0, le=4.0)


class StudentUpdateRequest(BaseModel):
    full_name: Optional[str] = None
    email: Optional[EmailStr] = None
    grade_level: Optional[str] = None
    stream: Optional[str] = None
    attendance_percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    total_classes: Optional[int] = Field(default=None, ge=1)
    attended_classes: Optional[int] = Field(default=None, ge=0)
    exam_marks: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    assignment_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    study_hours_per_week: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    previous_gpa: Optional[float] = Field(default=None, ge=0.0, le=4.0)


class AttendanceUpdateRequest(BaseModel):
    attendance_date: Optional[date] = None
    status: str = Field(default="Present", pattern="^(Present|Absent|Late)$")
    remarks: Optional[str] = None
    total_classes: Optional[int] = Field(default=None, ge=1)
    attended_classes: Optional[int] = Field(default=None, ge=0)
    attendance_percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class MarksUpdateRequest(BaseModel):
    exam_marks: float = Field(..., ge=0.0, le=100.0)
    assignment_score: float = Field(..., ge=0.0, le=100.0)
    study_hours_per_week: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    previous_gpa: Optional[float] = Field(default=None, ge=0.0, le=4.0)


# ============================================================================
# Machine Learning & Generative AI Schemas
# ============================================================================

class MLPredictRequest(BaseModel):
    attendance_percentage: float = Field(..., ge=0.0, le=100.0)
    exam_marks: float = Field(..., ge=0.0, le=100.0)
    assignment_score: float = Field(..., ge=0.0, le=100.0)
    study_hours_per_week: float = Field(default=12.0, ge=0.0, le=60.0)
    previous_gpa: float = Field(default=3.0, ge=0.0, le=4.0)


class MLPredictResponse(BaseModel):
    predicted_category: str
    confidence_percentage: float
    class_probabilities: Dict[str, float]
    feature_importances: Dict[str, float]
    input_features: Dict[str, float]
    algorithm: str = "Decision Tree Classifier (CART Gini)"


class GenAIReportRequest(BaseModel):
    student_id: Optional[int] = None
    student_name: str = "Student"
    grade_level: str = "Grade 10"
    stream: str = "Computer Science"
    attendance_percentage: float = Field(..., ge=0.0, le=100.0)
    exam_marks: float = Field(..., ge=0.0, le=100.0)
    assignment_score: float = Field(..., ge=0.0, le=100.0)
    study_hours_per_week: float = Field(default=12.0, ge=0.0, le=60.0)
    previous_gpa: float = Field(default=3.0, ge=0.0, le=4.0)
    predicted_category: Optional[str] = None
    groq_api_key: Optional[str] = None


class StudentResponse(BaseModel):
    id: int
    student_code: str
    full_name: str
    email: str
    grade_level: str
    stream: str
    attendance_percentage: float
    total_classes: int
    attended_classes: int
    exam_marks: float
    assignment_score: float
    study_hours_per_week: float
    previous_gpa: float
    predicted_category: Optional[str] = None
    prediction_confidence: Optional[float] = None
    latest_ai_report: Optional[str] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True
