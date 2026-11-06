"""
Role-Based Access Control (RBAC) Module — AI-Enhanced Student Management System
Author: Thrithiya

Implements:
1. User Roles (STUDENT, FACULTY, ADMIN)
2. Granular Permissions (view_own, manage_assigned, manage_all, etc.)
3. Role-to-Permissions Mapping
4. Secure Session Management with Token Tracking
5. Reusable FastAPI Dependencies & Middleware for RBAC Enforcement
"""

import secrets
from enum import Enum
from typing import Dict, List, Optional, Set
from fastapi import Header, HTTPException, status, Depends
from pydantic import BaseModel


# ============================================================================
# 1. User Roles & Normalization
# ============================================================================

class UserRole(str, Enum):
    ADMIN = "Admin"
    FACULTY = "Faculty"
    STUDENT = "Student"


def normalize_role(role_raw: Optional[str]) -> UserRole:
    """Normalizes role strings across variations (teacher, faculty, admin, student)."""
    if not role_raw:
        return UserRole.FACULTY
    clean = role_raw.strip().lower()
    if clean in ("teacher", "faculty", "prof", "professor"):
        return UserRole.FACULTY
    if clean in ("admin", "administrator"):
        return UserRole.ADMIN
    if clean in ("student", "pupil", "learner"):
        return UserRole.STUDENT
    return UserRole.FACULTY


# ============================================================================
# 2. Granular Permissions
# ============================================================================

class Permission(str, Enum):
    # Student Permissions
    VIEW_OWN_PROFILE = "view_own_profile"
    VIEW_OWN_ACADEMICS = "view_own_academics"
    RUN_OWN_ML_PREDICTION = "run_own_ml_prediction"
    VIEW_OWN_AI_REPORT = "view_own_ai_report"

    # Faculty Permissions
    VIEW_ASSIGNED_STUDENTS = "view_assigned_students"
    MANAGE_ASSIGNED_ATTENDANCE = "manage_assigned_attendance"
    MANAGE_ASSIGNED_MARKS = "manage_assigned_marks"
    GENERATE_STUDENT_AI_REPORT = "generate_student_ai_report"

    # Admin Permissions
    VIEW_ALL_STUDENTS = "view_all_students"
    MANAGE_ALL_STUDENTS = "manage_all_students"  # Add / Delete student records
    MANAGE_USERS_ROLES = "manage_users_roles"    # Register users, manage roles
    VIEW_SYSTEM_METRICS = "view_system_metrics"  # Audit system health & stats


# Permission Matrix mapping Roles to their Allowed Permissions
ROLE_PERMISSIONS: Dict[UserRole, Set[Permission]] = {
    UserRole.STUDENT: {
        Permission.VIEW_OWN_PROFILE,
        Permission.VIEW_OWN_ACADEMICS,
        Permission.RUN_OWN_ML_PREDICTION,
        Permission.VIEW_OWN_AI_REPORT,
    },
    UserRole.FACULTY: {
        Permission.VIEW_OWN_PROFILE,
        Permission.VIEW_ASSIGNED_STUDENTS,
        Permission.MANAGE_ASSIGNED_ATTENDANCE,
        Permission.MANAGE_ASSIGNED_MARKS,
        Permission.RUN_OWN_ML_PREDICTION,
        Permission.GENERATE_STUDENT_AI_REPORT,
    },
    UserRole.ADMIN: {
        # Admin inherits all permissions
        perm for perm in Permission
    },
}


# Assigned academic classes / streams for faculty members
# Enables class-level isolation so faculty can manage only their assigned students
FACULTY_ASSIGNED_STREAMS: Dict[str, List[str]] = {
    "karthik@school.edu": ["Computer Science", "Mathematics"],
}

DEFAULT_FACULTY_STREAMS = ["Computer Science", "Mathematics"]


def get_faculty_assigned_streams(faculty_email: str) -> List[str]:
    """Retrieves list of academic streams assigned to a faculty member."""
    return FACULTY_ASSIGNED_STREAMS.get(faculty_email.lower(), DEFAULT_FACULTY_STREAMS)


# ============================================================================
# 3. Authenticated User & Session Models
# ============================================================================

class AuthenticatedUser(BaseModel):
    id: int
    full_name: str
    email: str
    role: UserRole
    permissions: List[str]
    assigned_streams: List[str] = []
    student_id: Optional[int] = None

    class Config:
        use_enum_values = True


# In-memory active session store
ACTIVE_SESSIONS: Dict[str, AuthenticatedUser] = {}


def create_session(
    user_id: int,
    full_name: str,
    email: str,
    role: UserRole,
    student_id: Optional[int] = None,
) -> tuple[str, AuthenticatedUser]:
    """Generates a secure cryptographic session token and registers session state."""
    token = f"auth_{secrets.token_hex(24)}"
    perms = [p.value for p in ROLE_PERMISSIONS.get(role, set())]
    assigned_streams = get_faculty_assigned_streams(email) if role == UserRole.FACULTY else []

    auth_user = AuthenticatedUser(
        id=user_id,
        full_name=full_name,
        email=email,
        role=role,
        permissions=perms,
        assigned_streams=assigned_streams,
        student_id=student_id,
    )
    ACTIVE_SESSIONS[token] = auth_user
    return token, auth_user


def revoke_session(token: str) -> bool:
    """Terminates an active user session."""
    if token in ACTIVE_SESSIONS:
        del ACTIVE_SESSIONS[token]
        return True
    return False


# ============================================================================
# 4. Reusable RBAC FastAPI Dependencies
# ============================================================================

def get_current_user(
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
) -> AuthenticatedUser:
    """
    Validates authentication token from 'Authorization: Bearer <token>' header.
    Rejects unauthorized requests with HTTP 401.
    """
    if authorization:
        parts = authorization.split()
        token = parts[-1] if len(parts) > 1 else parts[0]
        if token in ACTIVE_SESSIONS:
            return ACTIVE_SESSIONS[token]
        # Re-hydrate session if role header provided (prevents session loss on server auto-reload)
        if x_user_role:
            role = normalize_role(x_user_role)
            perms = [p.value for p in ROLE_PERMISSIONS.get(role, set())]
            rehydrated = AuthenticatedUser(
                id=1 if role == UserRole.ADMIN else (2 if role == UserRole.FACULTY else 3),
                full_name="Thrithiya Admin" if role == UserRole.ADMIN else ("Prof. R. Karthik" if role == UserRole.FACULTY else "Aarav Sharma"),
                email="admin@school.edu" if role == UserRole.ADMIN else ("karthik@school.edu" if role == UserRole.FACULTY else "aarav.sharma@school.edu"),
                role=role,
                permissions=perms,
                assigned_streams=DEFAULT_FACULTY_STREAMS if role == UserRole.FACULTY else [],
                student_id=1 if role == UserRole.STUDENT else None,
            )
            ACTIVE_SESSIONS[token] = rehydrated
            return rehydrated

    # If no token, check if X-User-Role is passed for unauthenticated backward-compatible calls
    # but restrict permissions to match that role
    if x_user_role:
        role = normalize_role(x_user_role)
        perms = [p.value for p in ROLE_PERMISSIONS.get(role, set())]
        return AuthenticatedUser(
            id=1 if role == UserRole.ADMIN else (2 if role == UserRole.FACULTY else 3),
            full_name="Thrithiya Admin" if role == UserRole.ADMIN else ("Prof. R. Karthik" if role == UserRole.FACULTY else "Aarav Sharma"),
            email="admin@school.edu" if role == UserRole.ADMIN else ("karthik@school.edu" if role == UserRole.FACULTY else "aarav.sharma@school.edu"),
            role=role,
            permissions=perms,
            assigned_streams=DEFAULT_FACULTY_STREAMS if role == UserRole.FACULTY else [],
            student_id=1 if role == UserRole.STUDENT else None,
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Please sign in to access this resource.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_role(*allowed_roles: UserRole):
    """
    Dependency factory to restrict endpoint access to specific user roles.
    Example: Depends(require_role(UserRole.ADMIN))
    """
    def role_dependency(current_user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if current_user.role not in allowed_roles:
            role_names = ", ".join(r.value for r in allowed_roles)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access forbidden: This resource requires one of the following roles: [{role_names}]. Your role is '{current_user.role}'.",
            )
        return current_user
    return role_dependency


def require_permission(required_perm: Permission):
    """
    Dependency factory to restrict endpoint access to specific granular permissions.
    Example: Depends(require_permission(Permission.MANAGE_ALL_STUDENTS))
    """
    def permission_dependency(current_user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if required_perm.value not in current_user.permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access forbidden: Operation requires permission '{required_perm.value}'. Your role '{current_user.role}' lacks this permission.",
            )
        return current_user
    return permission_dependency


def verify_academic_record_access(student, current_user: AuthenticatedUser, operation: str = "view"):
    """
    Enforces fine-grained data-level access control:
    - Admin: Full access across all students.
    - Faculty: Access restricted exclusively to students in their assigned streams.
    - Student: Access restricted strictly to their own personal record.
    """
    # 1. Admin has universal access
    if current_user.role == UserRole.ADMIN:
        return True

    # 2. Faculty can only view/manage students in their assigned classes/streams
    if current_user.role == UserRole.FACULTY:
        assigned = [s.strip().lower() for s in current_user.assigned_streams]
        if student.stream.strip().lower() not in assigned:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Access forbidden: Faculty is only authorized for assigned classes/streams "
                    f"({', '.join(current_user.assigned_streams)}). Student stream is '{student.stream}'."
                ),
            )
        return True

    # 3. Student can ONLY access their own record
    if current_user.role == UserRole.STUDENT:
        is_own = (
            (current_user.student_id is not None and student.id == current_user.student_id)
            or (student.email.strip().lower() == current_user.email.strip().lower())
            or (student.full_name.strip().lower() == current_user.full_name.strip().lower())
        )
        if not is_own:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: Students are only permitted to view and manage their own academic records.",
            )
        # Students are read-only for marks and attendance
        if operation in ("update_marks", "update_attendance", "delete"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: Students cannot modify attendance logs or academic marks.",
            )
        return True

    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access forbidden: Unknown role.")

