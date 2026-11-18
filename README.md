# AI-Enhanced Student Management Application for School

**Author:** Thrithiya  
**Tech Stack:** HTML5, CSS3, JavaScript (Frontend) • FastAPI (Backend) • MySQL / SQLite (Database) • Scikit-Learn Decision Tree (Machine Learning) • Groq LLM API (Generative AI) • Docker (Containerization)

---

## 1. Project Overview

The **AI-Enhanced Student Management Application** is a full-stack educational web platform engineered to streamline institutional administration, academic evaluation, attendance tracking, and individualized student feedback. It integrates **Role-Based Access Control (RBAC)**, **Machine Learning**, and **Generative AI** directly into academic workflows:

1. **Unified Common Login & Role-Based Access Control (RBAC)**:
   - **Single Unified Login Screen**: Clean, responsive, centered authentication interface for all three user roles (`Student`, `Faculty`, `Admin`).
   - **No Client-Side Role Selection**: Users never select or modify their role during login. The backend verifies credentials against the database and automatically identifies the user's role.
   - **Three Distinct Role Dashboards**:
     - **Admin Dashboard**: Universal institutional directory (all students across all grades/streams), student enrollment & deletion, system-wide metrics, and user account management.
     - **Faculty Academic Dashboard**: Dedicated academic workspace scoped strictly to assigned classes (*Computer Science & Mathematics*), with attendance logging and marks grading for assigned students.
     - **Student Academic Portal**: Personalized portal displaying personal GPA, attendance percentage, coursework scores, CART Decision Tree risk classification, and tailored AI report.
   - **Strict Route Protection & 403 Forbidden Enforcement**: Reusable backend middleware (`require_role`, `require_permission`) and client-side guards redirect unauthorized requests to a dedicated **403 Forbidden Access Denied** page.
   - **API Data Isolation**: Students only access their personal telemetry; faculty only view and modify students within their assigned streams; administrators retain universal visibility.

2. **Machine Learning Module (CART Decision Tree Classifier)**:
   - Trained a `DecisionTreeClassifier(criterion='gini', max_depth=5)` on `ML/student_performance_data.csv` (600 student records).
   - Evaluates attendance, exam scores, coursework assignments, study hours, and GPA to classify students into: `High Performer`, `Average Performer`, or `At Risk`.
   - Achieves **95.0% Test Accuracy** and **95.17% 5-Fold Cross-Validation Accuracy**.
   - Model artifacts (`student_model.pkl`, `label_encoder.pkl`, `model_metrics.json`) are dynamically loaded by the FastAPI backend for real-time inference.

3. **Generative AI Module (Groq LLM Report Generator)**:
   - Integrates with the **Groq Cloud API** (`llama-3.3-70b-versatile`) to synthesize real-time student academic telemetry into structured, personalized diagnostic reports.
   - Generates executive summaries, strengths analysis, areas for growth, and actionable 4-week academic recovery roadmaps.

4. **Production Deployment Ready**:
   - Containerized with multi-stage `Dockerfile`, `Procfile`, and `render.yaml` for 1-click cloud deployment on Render, Railway, or any Docker-compatible infrastructure.

---

## 2. Project Folder Structure

```text
Thrithiya_AI-Enhanced_student_management_system/
├── Dockerfile                                        # Multi-stage production container definition
├── Procfile                                          # Process file for Render / Railway / Heroku
├── render.yaml                                       # 1-Click deployment blueprint for Render.com
├── requirements.txt                                  # Root Python dependency specification
├── README.md                                         # Comprehensive project documentation
├── Project_Documentation.docx                        # Formal technical project report (Word)
├── Frontend/
│   ├── index.html                                    # Unified login & responsive 3-role dashboard UI
│   ├── styles.css                                    # Design system, theme variables, and responsive layout
│   └── app.js                                        # RBAC route guards, state sync, API client & views
├── Backend/
│   ├── main.py                                       # FastAPI REST API, static asset hosting & route controllers
│   ├── rbac.py                                       # Reusable RBAC dependencies, token tracking & permissions
│   ├── database.py                                   # SQLAlchemy engine with automatic SQLite fallback
│   ├── models.py                                     # ORM models (User, Student, AttendanceLog, AIReport)
│   ├── schemas.py                                    # Pydantic v2 request/response validation schemas
│   ├── ml_service.py                                 # Decision Tree model inference & metrics provider
│   ├── genai_service.py                              # Groq LLM API client & dynamic prompt builder
│   ├── schema.sql                                    # MySQL 8.0 schema DDL & initial seed records
│   └── requirements.txt                              # Backend package dependencies
└── ML/
    ├── ML_Student_Performance_Decision_Tree.ipynb    # Jupyter notebook (EDA, preprocessing, training)
    ├── train_model.py                                # Standalone CART Decision Tree training script
    ├── student_performance_data.csv                  # 600-record student academic dataset
    ├── student_model.pkl                             # Serialized Decision Tree Classifier (pickle)
    ├── label_encoder.pkl                             # Serialized target LabelEncoder (pickle)
    └── model_metrics.json                            # Model evaluation metrics & feature importances
```

---

## 3. Setup Instructions

### Prerequisites
- **Python 3.10+** (Python 3.10, 3.11, 3.12, 3.13 supported)
- **Database**: Integrated automatic SQLite database runs out-of-the-box (or connect to MySQL Server 8.0+)
- **Groq API Key**: Optional, for live LLM report generation

### Step 1: Install Dependencies
Open a terminal in the project root:
```bash
pip install -r requirements.txt
```

### Step 2: Start the Application Server
Run the FastAPI application from the project root:
```bash
python run.py
```
*(Alternative: `uvicorn run:app --reload --port 8000`, or `cd Backend && uvicorn main:app --reload`)*

### Step 3: Open in Your Browser
- Application URL: **`http://127.0.0.1:8000/`**
- Interactive Swagger API Documentation: **`http://127.0.0.1:8000/docs`**
- System Health Status: **`http://127.0.0.1:8000/api/system/status`**

### Step 4: Sign-In Credentials (Role-Based Demo Accounts)

The application features a **single unified login screen** at `http://127.0.0.1:8000/`. Users do not choose their role on the login page; the backend authenticates the credentials, securely identifies the role, and redirects the user to their designated dashboard:

| Role | Name | Email (Username) | Password | Target Dashboard & Permissions |
| :--- | :--- | :--- | :--- | :--- |
| **Admin** | Thrithiya | `admin@school.edu` | `admin123` | **Admin Dashboard**<br>• Universal access to all student records across all grades<br>• Enroll new students and delete records<br>• System-wide metrics and user account overview |
| **Faculty** | Prof. R. Karthik | `karthik@school.edu` | `teacher123` | **Faculty Academic Dashboard**<br>• Filtered view strictly for assigned streams (*Computer Science & Mathematics*)<br>• Log classroom attendance (`Present`/`Absent`/`Late`)<br>• Update exam scores, assignment marks, and GPA |
| **Student** | Aarav Sharma | `aarav.sharma@school.edu` | `student123` | **Student Academic Portal**<br>• Scoped strictly to personal telemetry (*STU1001*)<br>• View personal GPA, attendance %, and coursework scores<br>• View CART Decision Tree risk prediction & Groq LLM diagnostic report |

> **Note on Security:** Attempting to access restricted routes or APIs belonging to another role will trigger an immediate **403 Forbidden Access Denied** response.

---

## 4. Key REST API Endpoints

### Authentication & User Management
| Method | Endpoint | Access Level | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/auth/login` | Public | Single unified login; identifies role and returns session token |
| `POST` | `/api/auth/register` | Admin | Register a new system account with assigned role |
| `GET` | `/api/auth/me` | Authenticated | Returns current profile, assigned permissions, and student record |
| `POST` | `/api/auth/logout` | Authenticated | Revokes active authentication session |
| `GET` | `/api/auth/users` | Admin Only | Lists all registered accounts and role assignments |

### Student Management & Academic Tracking
| Method | Endpoint | Access Level | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/students` | Role Scoped | List students (Student $\rightarrow$ own; Faculty $\rightarrow$ assigned stream; Admin $\rightarrow$ all) |
| `POST` | `/api/students` | Admin Only | Enroll new student & run automatic ML classification |
| `GET` | `/api/students/{id}` | Role Scoped | Get detailed academic profile |
| `PUT` | `/api/students/{id}` | Admin / Faculty | Update student record & re-evaluate prediction |
| `DELETE` | `/api/students/{id}` | Admin Only | Delete student record |
| `PUT` | `/api/students/{id}/attendance` | Admin / Faculty | Update attendance status (`Present`/`Absent`/`Late`) or percentage |
| `PUT` | `/api/students/{id}/marks` | Admin / Faculty | Update exam marks, assignment score, study hours & GPA |

### Machine Learning & Generative AI
| Method | Endpoint | Access Level | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/ml/predict` | Authenticated | Run Decision Tree classification on custom or student parameters |
| `POST` | `/api/students/{id}/predict` | Role Scoped | Re-evaluate ML performance prediction for a specific student |
| `POST` | `/api/ai/generate-report` | Admin / Faculty | Generate dynamic Groq LLM diagnostic report |
| `POST` | `/api/students/{id}/report` | Role Scoped | Generate & persist Groq AI report for a specific student |
| `GET` | `/api/dashboard/stats` | Role Scoped | Aggregated KPI metrics scoped to user's authorized students |
| `GET` | `/api/system/status` | Public | Health audit: database backend, ML model status, Groq API readiness |

---

## 5. Cloud Deployment Guide

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/auth/register` | Register a new Admin, Teacher, or Student user |
| `POST` | `/api/auth/login` | Authenticate user credentials against MySQL `users` table |
| `GET` | `/api/students` | List all student records with optional search/category/grade filters |
| `POST` | `/api/students` | Create a new student record & trigger automatic ML prediction |
| `PUT` | `/api/students/{id}` | Update student record & re-evaluate Decision Tree prediction |
| `PUT` | `/api/students/{id}/attendance` | Log attendance (`Present`/`Absent`/`Late`) or update percentage |
| `PUT` | `/api/students/{id}/marks` | Update exam marks, assignment scores, study hours & GPA |
| `POST` | `/api/ml/predict` | Run Decision Tree classifier on custom or student academic metrics |
| `POST` | `/api/ai/generate-report` | Generate personalized student report via Groq LLM (`llama-3.3-70b-versatile`) |

---


