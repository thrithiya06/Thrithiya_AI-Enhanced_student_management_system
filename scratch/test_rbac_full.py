import sys
import os
import unittest

# Add Backend to path
backend_path = os.path.join(os.path.dirname(__file__), "..", "Backend")
sys.path.insert(0, os.path.abspath(backend_path))

import rbac
from rbac import (
    UserRole,
    Permission,
    normalize_role,
    create_session,
    AuthenticatedUser,
    verify_academic_record_access
)
from database import SessionLocal, get_db
import models
import schemas
import main

class TestRBACComprehensive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Setup DB session
        cls.db = SessionLocal()
        models.Base.metadata.create_all(bind=cls.db.bind)

        # Admin
        admin_user = cls.db.query(models.User).filter(models.User.email == "admin@school.edu").first()
        if not admin_user:
            admin_user = models.User(
                email="admin@school.edu",
                full_name="System Administrator",
                role="Admin",
                password_hash=main.hash_password("admin123")
            )
            cls.db.add(admin_user)

        # Faculty
        faculty_user = cls.db.query(models.User).filter(models.User.email == "karthik@school.edu").first()
        if not faculty_user:
            faculty_user = models.User(
                email="karthik@school.edu",
                full_name="Prof. Karthik Raman",
                role="Faculty",
                password_hash=main.hash_password("teacher123")
            )
            cls.db.add(faculty_user)
        else:
            faculty_user.role = "Faculty"

        # Student user
        student_user = cls.db.query(models.User).filter(models.User.email == "aarav.sharma@school.edu").first()
        if not student_user:
            student_user = models.User(
                email="aarav.sharma@school.edu",
                full_name="Aarav Sharma",
                role="Student",
                password_hash=main.hash_password("student123")
            )
            cls.db.add(student_user)

        # Ensure student records exist
        cls.s1 = cls.db.query(models.Student).filter(models.Student.email == "aarav.sharma@school.edu").first()
        if not cls.s1:
            cls.s1 = models.Student(
                student_code="STU1001",
                full_name="Aarav Sharma",
                email="aarav.sharma@school.edu",
                grade_level="Grade 12",
                stream="Computer Science",
                attendance_percentage=94.0,
                total_classes=100,
                attended_classes=94,
                exam_marks=91.5,
                assignment_score=93.0,
                study_hours_per_week=18.0,
                previous_gpa=3.85,
                predicted_category="High Performer",
                prediction_confidence=98.5
            )
            cls.db.add(cls.s1)

        # Student in Biology (outside faculty assigned streams)
        cls.s3 = cls.db.query(models.Student).filter(models.Student.email == "rohan.verma@school.edu").first()
        if not cls.s3:
            cls.s3 = models.Student(
                student_code="STU1003",
                full_name="Rohan Verma",
                email="rohan.verma@school.edu",
                grade_level="Grade 11",
                stream="Biology",
                attendance_percentage=72.0,
                total_classes=100,
                attended_classes=72,
                exam_marks=66.0,
                assignment_score=70.0,
                study_hours_per_week=9.5,
                previous_gpa=2.85,
                predicted_category="Average Performer",
                prediction_confidence=88.2
            )
            cls.db.add(cls.s3)
        else:
            # Ensure s3 is in Biology for this test
            cls.s3.stream = "Biology"

        cls.db.commit()
        cls.db.refresh(cls.s1)
        cls.db.refresh(cls.s3)

    def test_01_role_normalization_and_permissions(self):
        self.assertEqual(normalize_role("Admin"), UserRole.ADMIN)
        self.assertEqual(normalize_role("faculty"), UserRole.FACULTY)
        self.assertEqual(normalize_role("Teacher"), UserRole.FACULTY)
        self.assertEqual(normalize_role("Student"), UserRole.STUDENT)

        admin_perms = rbac.ROLE_PERMISSIONS[UserRole.ADMIN]
        self.assertIn(Permission.MANAGE_ALL_STUDENTS, admin_perms)
        self.assertIn(Permission.MANAGE_USERS_ROLES, admin_perms)

        faculty_perms = rbac.ROLE_PERMISSIONS[UserRole.FACULTY]
        self.assertIn(Permission.VIEW_ASSIGNED_STUDENTS, faculty_perms)
        self.assertIn(Permission.MANAGE_ASSIGNED_ATTENDANCE, faculty_perms)
        self.assertNotIn(Permission.MANAGE_USERS_ROLES, faculty_perms)
        self.assertNotIn(Permission.MANAGE_ALL_STUDENTS, faculty_perms)

        student_perms = rbac.ROLE_PERMISSIONS[UserRole.STUDENT]
        self.assertIn(Permission.VIEW_OWN_PROFILE, student_perms)
        self.assertNotIn(Permission.VIEW_ALL_STUDENTS, student_perms)
        self.assertNotIn(Permission.MANAGE_ASSIGNED_ATTENDANCE, student_perms)

    def test_02_student_data_isolation(self):
        student_user = self.db.query(models.User).filter(models.User.email == "aarav.sharma@school.edu").first()
        token, current_user = create_session(
            user_id=student_user.id,
            full_name=student_user.full_name,
            email=student_user.email,
            role=UserRole.STUDENT,
            student_id=self.s1.id
        )

        students = main.list_students(db=self.db, current_user=current_user)
        self.assertEqual(len(students), 1)
        self.assertEqual(students[0].email, "aarav.sharma@school.edu")

    def test_03_student_cannot_view_or_modify_other_student(self):
        student_user = self.db.query(models.User).filter(models.User.email == "aarav.sharma@school.edu").first()
        token, current_user = create_session(
            user_id=student_user.id,
            full_name=student_user.full_name,
            email=student_user.email,
            role=UserRole.STUDENT,
            student_id=self.s1.id
        )

        from fastapi import HTTPException
        # Accessing other student ID (s3) should raise HTTPException 403
        with self.assertRaises(HTTPException) as cm:
            main.get_student(student_id=self.s3.id, db=self.db, current_user=current_user)
        self.assertEqual(cm.exception.status_code, 403)

        # Attempt to delete student should raise 403
        with self.assertRaises(HTTPException) as cm:
            main.delete_student(student_id=self.s1.id, db=self.db, current_user=current_user)
        self.assertEqual(cm.exception.status_code, 403)

    def test_04_faculty_stream_restriction(self):
        faculty_user = self.db.query(models.User).filter(models.User.email == "karthik@school.edu").first()
        token, current_user = create_session(
            user_id=faculty_user.id,
            full_name=faculty_user.full_name,
            email=faculty_user.email,
            role=UserRole.FACULTY,
            student_id=None
        )

        # Faculty listing students: should see only Computer Science or Mathematics students
        students = main.list_students(db=self.db, current_user=current_user)
        for s in students:
            self.assertIn(s.stream, ["Computer Science", "Mathematics"])

        from fastapi import HTTPException
        # Faculty updating marks for student s1 (Computer Science) -> allowed
        marks_payload = schemas.MarksUpdateRequest(exam_marks=95.0, assignment_score=94.0)
        updated = main.update_student_marks(student_id=self.s1.id, payload=marks_payload, db=self.db, current_user=current_user)
        self.assertEqual(updated.exam_marks, 95.0)

        # Faculty updating marks for student s3 (Biology - unassigned stream) -> raises 403
        with self.assertRaises(HTTPException) as cm:
            main.update_student_marks(student_id=self.s3.id, payload=marks_payload, db=self.db, current_user=current_user)
        self.assertEqual(cm.exception.status_code, 403)

        # Faculty attempting to delete student -> raises 403
        with self.assertRaises(HTTPException) as cm:
            main.delete_student(student_id=self.s1.id, db=self.db, current_user=current_user)
        self.assertEqual(cm.exception.status_code, 403)

    def test_05_admin_full_access(self):
        admin_user = self.db.query(models.User).filter(models.User.email == "admin@school.edu").first()
        token, current_user = create_session(
            user_id=admin_user.id,
            full_name=admin_user.full_name,
            email=admin_user.email,
            role=UserRole.ADMIN,
            student_id=None
        )

        # Admin can view all students
        students = main.list_students(db=self.db, current_user=current_user)
        self.assertGreaterEqual(len(students), 2)

        # Admin can access student s3 (Biology)
        s3 = main.get_student(student_id=self.s3.id, db=self.db, current_user=current_user)
        self.assertEqual(s3.id, self.s3.id)

        # Admin can access user list
        users = main.list_users(db=self.db, current_user=current_user)
        self.assertGreaterEqual(len(users), 3)

    def test_06_login_unified_auto_identifies_role(self):
        # Student login using username prefix 'aarav'
        req = schemas.UserLoginRequest(email="aarav", password="student123")
        res = main.login_user(req, db=self.db)
        self.assertEqual(res["user"]["role"], "Student")
        self.assertIsNotNone(res["student_record"])
        self.assertEqual(res["student_record"]["student_code"], "STU1001")

        # Faculty login using username prefix 'karthik'
        req = schemas.UserLoginRequest(email="karthik", password="teacher123")
        res = main.login_user(req, db=self.db)
        self.assertEqual(res["user"]["role"], "Faculty")
        self.assertIn("Computer Science", res["user"]["assigned_streams"])

        # Admin login using username prefix 'admin'
        req = schemas.UserLoginRequest(email="admin", password="admin123")
        res = main.login_user(req, db=self.db)
        self.assertEqual(res["user"]["role"], "Admin")
        self.assertIn(Permission.MANAGE_USERS_ROLES.value, res["user"]["permissions"])

if __name__ == "__main__":
    unittest.main()
