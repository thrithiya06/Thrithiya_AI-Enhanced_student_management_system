import sys
import os
import unittest
from fastapi.testclient import TestClient

# Add Backend to path
backend_path = os.path.join(os.path.dirname(__file__), "..", "Backend")
sys.path.insert(0, os.path.abspath(backend_path))

from main import app

class TestRBACRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_unified_login_and_headers(self):
        # 1. Login as Student
        res = self.client.post("/api/auth/login", json={"email": "aarav", "password": "student123"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        student_token = data["token"]
        self.assertEqual(data["user"]["role"], "Student")

        # Student cannot access /api/auth/users (Admin only)
        res_users = self.client.get("/api/auth/users", headers={"Authorization": f"Bearer {student_token}"})
        self.assertEqual(res_users.status_code, 403)

        # 2. Login as Faculty
        res = self.client.post("/api/auth/login", json={"email": "karthik", "password": "teacher123"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        faculty_token = data["token"]
        self.assertEqual(data["user"]["role"], "Faculty")

        # Faculty cannot access /api/auth/users
        res_users = self.client.get("/api/auth/users", headers={"Authorization": f"Bearer {faculty_token}"})
        self.assertEqual(res_users.status_code, 403)

        # 3. Login as Admin
        res = self.client.post("/api/auth/login", json={"email": "admin", "password": "admin123"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        admin_token = data["token"]
        self.assertEqual(data["user"]["role"], "Admin")

        # Admin CAN access /api/auth/users
        res_users = self.client.get("/api/auth/users", headers={"Authorization": f"Bearer {admin_token}"})
        self.assertEqual(res_users.status_code, 200)

        # Logout test
        res_logout = self.client.post("/api/auth/logout", headers={"Authorization": f"Bearer {admin_token}"})
        self.assertEqual(res_logout.status_code, 200)

        # After logout, accessing protected route with revoked token returns 401
        res_after = self.client.get("/api/auth/users", headers={"Authorization": f"Bearer {admin_token}"})
        self.assertEqual(res_after.status_code, 401)

if __name__ == "__main__":
    unittest.main()

