# AI-Enhanced Student Management Application for School

**Author:** Thrithiya  
**Project Category:** Full-Stack Web Application with Integrated Machine Learning & Generative AI  
**Repository Name:** Thrithiya_AI-Enhanced_student_management_system  

---

## 1. Project Overview

The **AI-Enhanced Student Management Application** is a production-ready, full-stack educational web platform engineered to streamline institutional administration, academic evaluation, attendance tracking, and individualized student feedback. It integrates **Role-Based Access Control (RBAC)**, **Predictive Machine Learning (Decision Tree Classifier)**, and **Generative AI (Groq LLM Diagnostic Engine)** directly into real-time academic workflows:

1. **Unified Common Login & Role-Based Access Control (RBAC)**:
   - **Single Unified Login Screen**: Clean, responsive, centered authentication interface for all three user roles (`Student`, `Faculty`, `Admin`).
   - **No Client-Side Role Selection**: Users never manually select or tamper with their role during login. The backend authenticates credentials against the database, validates permissions, and automatically identifies the user's role.
   - **Three Distinct Role Dashboards**:
     - **Admin Dashboard**: Universal institutional directory (all students across all grades/streams), student enrollment & deletion, system-wide metrics, and user account management.
     - **Faculty Academic Dashboard**: Dedicated academic workspace scoped strictly to assigned classes (*Computer Science & Mathematics*), with attendance logging and marks grading for assigned students.
     - **Student Academic Portal**: Personalized portal displaying personal GPA, attendance percentage, coursework scores, CART Decision Tree risk classification, and tailored AI diagnostic report.
   - **Strict Route Protection & 403 Forbidden Enforcement**: Reusable backend middleware (`require_role`, `require_permission`) and client-side route guards redirect unauthorized requests to a dedicated **403 Forbidden Access Denied** page.
   - **API Data Isolation**: Students only access their personal telemetry; faculty only view and modify students within their assigned streams; administrators retain universal visibility.

2. **Machine Learning Module (CART Decision Tree Classifier)**:
   - Trained a `DecisionTreeClassifier(criterion='gini', max_depth=5)` on `ML/student_performance_data.csv` (600 student records).
   - Evaluates attendance, exam scores, coursework assignments, study hours, and GPA to classify students into: `High Performer`, `Average Performer`, or `At Risk`.
   - Achieves **95.0% Test Accuracy** and **95.17% 5-Fold Cross-Validation Accuracy**.
   - Model artifacts (`student_model.pkl`, `label_encoder.pkl`, `model_metrics.json`) are dynamically loaded by the FastAPI backend for real-time inference.

3. **Generative AI Module (Groq LLM Report Generator)**:
   - Integrates with the **Groq Cloud API** (`llama-3.3-70b-versatile`) to synthesize real-time student academic telemetry into structured, personalized diagnostic reports.
   - Generates executive summaries, strengths analysis, areas for growth, and actionable 4-week academic recovery roadmaps.
   - Includes an intelligent built-in fallback report generator ensuring zero disruption when offline.

4. **Production Deployment Ready**:
   - Containerized with multi-stage `Dockerfile`, `Procfile`, and `render.yaml` for 1-click cloud deployment on Render, Railway, or any Docker-compatible infrastructure.

---

## 2. Technologies Used

| Layer | Technologies & Frameworks | Description / Purpose |
| :--- | :--- | :--- |
| **Frontend** | HTML5, CSS3, JavaScript (ES6+) | Vanilla responsive UI, Single Page Architecture, Role-Based DOM rendering, modal managers |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, Starlette | High-performance asynchronous REST API, route handlers, RBAC security dependencies |
| **Database** | MySQL 8.0, SQLAlchemy 2.0, PyMySQL, SQLite | Relational database schema with dual-engine support and zero-configuration SQLite fallback |
| **Machine Learning** | Scikit-Learn, Pandas, NumPy, Joblib | CART Decision Tree classification pipeline, multi-class evaluation, model serialization |
| **Generative AI** | Groq Cloud SDK, Llama-3.3-70b-versatile | Automated academic narrative generation, performance diagnosis, customized study roadmaps |
| **Authentication** | SHA-256 PBKDF2 Password Hashing, Bearer Tokens | Secure role authentication, session tracking, permission validation |
| **DevOps & Deploy** | Docker, Gunicorn/Uvicorn workers, Render/Railway | Containerized microservice deployment with multi-stage build |

---

## 3. Project Directory Structure

```text
Thrithiya_AI-Enhanced_student_management_system/
├── Documentation/
│   └── Project_Documentation.docx                    # Comprehensive technical report & specification
├── Frontend/
│   ├── index.html                                    # Unified login & responsive 3-role dashboard UI
│   ├── styles.css                                    # Theme variables, glassmorphic cards, layout styling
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
├── ML/
│   ├── ML_Student_Performance_Decision_Tree.ipynb    # Jupyter notebook (EDA, preprocessing, training)
│   ├── train_model.py                                # Standalone CART Decision Tree training script
│   ├── student_performance_data.csv                  # 600-record student academic dataset
│   ├── student_model.pkl                             # Serialized Decision Tree Classifier (pickle)
│   ├── label_encoder.pkl                             # Serialized target LabelEncoder (pickle)
│   └── model_metrics.json                            # Model evaluation metrics & feature importances
├── run.py                                            # Root application launcher & proxy entry-point
├── requirements.txt                                  # Root Python dependency specification
├── Dockerfile                                        # Multi-stage production container definition
├── Procfile                                          # Process file for Render / Railway / Heroku
├── render.yaml                                       # 1-Click deployment blueprint for Render.com
└── README.md                                         # Project overview, setup, running steps & documentation
```

---

## 4. Setup & Installation Instructions

### Prerequisites
- **Python 3.10+** (Tested on Python 3.10, 3.11, 3.12, 3.13)
- **Web Browser**: Chrome, Edge, Firefox, or Safari
- **MySQL 8.0+** (Optional: the system automatically falls back to an embedded SQLite database if MySQL is not running)

### Step 1: Install Dependencies
Open a terminal in the project root directory and execute:
```bash
pip install -r requirements.txt
```

---

## 5. Steps to Run the Backend

You can start the backend application server using any of the following convenient methods:

### Method A: From the Project Root Directory (Recommended)
Run the root launcher script:
```bash
python run.py
```
*Or using Uvicorn directly from root:*
```bash
uvicorn run:app --reload --port 8000
```

### Method B: From the Backend Directory
Navigate into the `Backend/` directory and run:
```bash
cd Backend
uvicorn main:app --reload --port 8000
```

The backend server will start at **`http://127.0.0.1:8000`**.  
Interactive Swagger documentation will be available at **`http://127.0.0.1:8000/docs`**.

---

## 6. Steps to Run the Frontend

The application uses an integrated full-stack architecture where the FastAPI backend directly mounts and hosts the `Frontend/` assets.

### Option 1: Integrated Browser Access (Recommended)
1. Start the backend as described in Section 5.
2. Open your web browser and navigate to:
   ```text
   http://127.0.0.1:8000/
   ```
   The unified login page and all role dashboards load immediately.

### Option 2: Standalone Static Server (Optional)
If you wish to serve frontend static assets separately from the API:
1. Open a terminal in the `Frontend/` folder.
2. Run Python's built-in HTTP server:
   ```bash
   python -m http.server 5500
   ```
3. Open `http://127.0.0.1:5500/` in your browser (it will communicate with the backend running on port 8000 via CORS).

---

## 7. Database Setup Details

The application features **dual-engine database support** managed via SQLAlchemy:

### 1. MySQL 8.0 Production Setup (Primary)
- The schema definition and initial seed records are defined in `Backend/schema.sql`.
- To initialize the MySQL database manually:
  ```bash
  mysql -u root -p < Backend/schema.sql
  ```
- The schema creates the database `student_management_db` and four core tables:
  1. `users`: Stores account credentials, hashed passwords (PBKDF2), and roles (`Admin`, `Teacher`, `Student`).
  2. `students`: Academic telemetry, attendance %, GPA, exam marks, and prediction categories.
  3. `attendance_logs`: Granular historical attendance entries (`Present`, `Absent`, `Late`).
  4. `ai_reports`: Historical Groq LLM diagnostic reports with timestamps and model metadata.

### 2. Embedded SQLite Database (Automatic Zero-Config Fallback)
- If a local MySQL server is not detected, the application automatically initializes a local SQLite database (`Backend/student_management_local.db`).
- All tables and sample student records are automatically seeded upon startup.
- **No manual database installation or server startup is required** to test and run the project immediately.

---

## 8. Machine Learning Model Details

- **Algorithm**: CART Decision Tree Classifier (`criterion='gini'`, `max_depth=5`)
- **Dataset**: `ML/student_performance_data.csv` (600 representative academic records across 5 streams)
- **Input Features**:
  1. `attendance_percentage`: Classroom attendance rate (0% - 100%)
  2. `exam_marks`: Standardized examination scores (0 - 100)
  3. `assignment_score`: Continuous coursework evaluation (0 - 100)
  4. `study_hours_per_week`: Self-directed weekly study duration (0 - 30 hrs)
  5. `previous_gpa`: Cumulative Grade Point Average (0.0 - 4.0)
- **Target Classes**:
  - `High Performer`: High probability of academic excellence and honors
  - `Average Performer`: Meets standard performance metrics with room for growth
  - `At Risk`: Academic indicators below required thresholds; requires timely intervention
- **Model Accuracy & Validation**:
  - **Test Set Accuracy**: **95.0%**
  - **5-Fold Cross-Validation Accuracy**: **95.17% ± 1.6%**
  - Precision / Recall / F1-Scores exceeding 0.94 across all three performance categories.
- **Model Retraining**:
  You can re-train and re-evaluate the model at any time by running:
  ```bash
  python ML/train_model.py
  ```
  The script regenerates `student_model.pkl`, `label_encoder.pkl`, and updates `model_metrics.json`.

---

## 9. Generative AI & API Key Instructions

- **Provider**: Groq Cloud AI Platform
- **Model**: `llama-3.3-70b-versatile` (State-of-the-Art Open-Weights LLM)
- **Functionality**: Synthesizes multi-dimensional student academic metrics (attendance %, exam score, assignment completion, study hours, GPA, and Decision Tree risk classification) into structured academic diagnostic reports.
- **Generated Report Sections**:
  1. Executive Summary & Diagnostic Score
  2. Academic Strengths & Mastery Areas
  3. Risk Factors & Vulnerabilities
  4. 4-Week Tailored Actionable Recovery Roadmap
- **Configuring Your API Key**:
  You can supply your Groq API key via system environment variables:
  - **Windows (Command Prompt)**:
    ```cmd
    set GROQ_API_KEY=gsk_your_groq_api_key_here
    ```
  - **Windows (PowerShell)**:
    ```powershell
    $env:GROQ_API_KEY="gsk_your_groq_api_key_here"
    ```
  - **Linux / macOS**:
    ```bash
    export GROQ_API_KEY="gsk_your_groq_api_key_here"
    ```
- **Offline / Graceful Fallback**:
  If a Groq API key is not configured or internet access is unavailable, the application automatically engages its built-in rule-based expert diagnostic generator, ensuring uninterrupted evaluation and demonstration.

---

## 10. Role-Based Access Control (RBAC) & Sign-In Credentials

All users log in through the **single common login interface** at `http://127.0.0.1:8000/`. The backend verifies credentials against the database, determines role authorization, and redirects to the designated dashboard:

| Role | User Account Name | Email (Username) | Password | Authorized Dashboard & Access Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Admin** | Thrithiya | `admin@school.edu` | `admin123` | **Admin Dashboard**<br>• Universal visibility across all grades and streams<br>• Enroll new students and delete records<br>• Institutional KPI analytics and user account management |
| **Faculty** | Prof. R. Karthik | `karthik@school.edu` | `teacher123` | **Faculty Academic Dashboard**<br>• Scoped strictly to assigned streams (*Computer Science & Mathematics*)<br>• Log classroom attendance (`Present` / `Absent` / `Late`)<br>• Update examination marks, assignment scores, and GPA |
| **Student** | Aarav Sharma | `aarav.sharma@school.edu` | `student123` | **Student Academic Portal**<br>• Scoped strictly to personal telemetry (*STU1001*)<br>• View personal GPA, attendance %, and coursework scores<br>• View CART Decision Tree risk prediction & Groq LLM diagnostic report |

> **Security Guard:** Any attempt to access restricted routes or APIs belonging to another role triggers an immediate **403 Forbidden Access Denied** response.

---

## 11. Key REST API Endpoints

### Authentication & Users
| Method | Endpoint | Access Level | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/auth/login` | Public | Single unified login; verifies credentials and returns session token |
| `POST` | `/api/auth/register` | Admin | Register a new system account with designated role |
| `GET` | `/api/auth/me` | Authenticated | Returns current profile, assigned permissions, and student mapping |
| `POST` | `/api/auth/logout` | Authenticated | Revokes active authentication session |
| `GET` | `/api/auth/users` | Admin Only | Lists all registered accounts and role assignments |

### Student Management & Academic Tracking
| Method | Endpoint | Access Level | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/students` | Role Scoped | List students (Student $\rightarrow$ own; Faculty $\rightarrow$ assigned stream; Admin $\rightarrow$ all) |
| `POST` | `/api/students` | Admin Only | Enroll new student & trigger automatic ML prediction |
| `GET` | `/api/students/{id}` | Role Scoped | Retrieve detailed academic profile |
| `PUT` | `/api/students/{id}` | Admin / Faculty | Update student record & re-evaluate Decision Tree prediction |
| `DELETE` | `/api/students/{id}` | Admin Only | Delete student record |
| `PUT` | `/api/students/{id}/attendance` | Admin / Faculty | Update attendance status (`Present`/`Absent`/`Late`) or percentage |
| `PUT` | `/api/students/{id}/marks` | Admin / Faculty | Update exam marks, assignment scores, study hours & GPA |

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

## 12. Production Cloud Deployment

The repository includes pre-configured container definitions for 1-click cloud deployment:

### Docker Container Build & Run
```bash
# Build the production Docker image
docker build -t student-management-app .

# Run the container
docker run -p 8000:8000 -e GROQ_API_KEY="your_api_key" student-management-app
```

### 1-Click Cloud Deployment
- **Render.com**: Connect the GitHub repository; the provided `render.yaml` automatically configures the web service and environment.
- **Railway.app / Heroku**: Deploys directly using the included `Procfile`.
