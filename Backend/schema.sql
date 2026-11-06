-- ============================================================================
-- AI-Enhanced Student Management System — MySQL Database Schema
-- Author: Thrithiya
-- Database: MySQL 8.0+
-- ============================================================================

CREATE DATABASE IF NOT EXISTS student_management_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE student_management_db;

-- 1. Users Table (Authentication & Role-Based Access)
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(150) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role ENUM('Admin', 'Teacher', 'Student') NOT NULL DEFAULT 'Teacher',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Students Table (Core Academic Records, Attendance, Marks & ML Predictions)
CREATE TABLE IF NOT EXISTS students (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_code VARCHAR(30) NOT NULL UNIQUE,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(150) NOT NULL UNIQUE,
    grade_level VARCHAR(30) NOT NULL DEFAULT 'Grade 10',
    stream VARCHAR(60) NOT NULL DEFAULT 'Computer Science',
    attendance_percentage FLOAT NOT NULL DEFAULT 85.0,
    total_classes INT NOT NULL DEFAULT 100,
    attended_classes INT NOT NULL DEFAULT 85,
    exam_marks FLOAT NOT NULL DEFAULT 75.0,
    assignment_score FLOAT NOT NULL DEFAULT 78.0,
    study_hours_per_week FLOAT NOT NULL DEFAULT 12.0,
    previous_gpa FLOAT NOT NULL DEFAULT 3.2,
    predicted_category VARCHAR(50) DEFAULT NULL,
    prediction_confidence FLOAT DEFAULT NULL,
    latest_ai_report TEXT DEFAULT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. Attendance Logs Table (Daily/Session Attendance Tracking)
CREATE TABLE IF NOT EXISTS attendance_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT NOT NULL,
    attendance_date DATE NOT NULL,
    status ENUM('Present', 'Absent', 'Late') NOT NULL DEFAULT 'Present',
    remarks VARCHAR(255) DEFAULT NULL,
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_attendance_student
        FOREIGN KEY (student_id) REFERENCES students(id)
        ON DELETE CASCADE
);

-- 4. AI Performance Reports History Table (Groq LLM Generated Reports)
CREATE TABLE IF NOT EXISTS ai_reports (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT NOT NULL,
    predicted_category VARCHAR(50) NOT NULL,
    report_content TEXT NOT NULL,
    llm_model VARCHAR(80) NOT NULL DEFAULT 'llama-3.3-70b-versatile',
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_report_student
        FOREIGN KEY (student_id) REFERENCES students(id)
        ON DELETE CASCADE
);

-- ============================================================================
-- Seed Initial Users & Sample Students
-- ============================================================================

INSERT IGNORE INTO users (id, full_name, email, password_hash, role) VALUES
(1, 'Thrithiya Admin', 'admin@school.edu', 'pbkdf2:sha256:admin123', 'Admin'),
(2, 'Prof. R. Karthik', 'karthik@school.edu', 'pbkdf2:sha256:teacher123', 'Teacher'),
(3, 'Aarav Sharma', 'aarav.sharma@school.edu', 'pbkdf2:sha256:student123', 'Student');

INSERT IGNORE INTO students (
    student_code, full_name, email, grade_level, stream,
    attendance_percentage, total_classes, attended_classes,
    exam_marks, assignment_score, study_hours_per_week, previous_gpa,
    predicted_category, prediction_confidence, latest_ai_report
) VALUES
('STU1001', 'Aarav Sharma', 'aarav.sharma@school.edu', 'Grade 12', 'Computer Science',
 94.0, 100, 94, 91.5, 93.0, 18.0, 3.85, 'High Performer', 98.5,
 'Aarav demonstrates exemplary attendance (94.0%) and outstanding mastery across both examinations (91.5%) and coursework assignments (93.0%). Recommended Action: Encourage participation in advanced competitive programming and peer mentorship.'),
('STU1002', 'Diya Nair', 'diya.nair@school.edu', 'Grade 11', 'Mathematics',
 88.0, 100, 88, 84.0, 87.5, 15.5, 3.65, 'High Performer', 95.2,
 'Diya maintains strong classroom engagement (88.0% attendance) and consistent analytical performance in exams (84.0%) and assignments (87.5%). Recommended Action: Introduce Olympiad-level problem sets to further stretch quantitative reasoning.'),
('STU1003', 'Rohan Verma', 'rohan.verma@school.edu', 'Grade 10', 'Physics',
 76.0, 100, 76, 65.0, 74.0, 10.5, 2.85, 'Average Performer', 91.0,
 'The student has moderate attendance (76.0%) and average academic performance. Assignment scores (74.0%) are consistent, but exam performance (65.0%) needs improvement. It is recommended to focus more on structured revision and regular weekly practice tests to achieve better results.'),
('STU1004', 'Sneha Iyer', 'sneha.iyer@school.edu', 'Grade 12', 'Biology',
 79.5, 100, 80, 68.5, 72.0, 11.0, 2.95, 'Average Performer', 89.4,
 'Sneha shows steady assignment completion (72.0%) and acceptable attendance (79.5%), though mid-term examination scores (68.5%) indicate gaps in concept retention under timed conditions. Recommended Action: Practice active recall and diagram-based revision 30 minutes daily.'),
('STU1005', 'Vikram Aditya', 'vikram.aditya@school.edu', 'Grade 11', 'Commerce',
 56.0, 100, 56, 43.0, 49.0, 5.0, 1.85, 'At Risk', 96.8,
 'Vikram is currently classified as At Risk due to low attendance (56.0%) and below-threshold examination (43.0%) and assignment (49.0%) scores. Immediate intervention is recommended: schedule a parent-faculty counseling session, implement a daily attendance check-in, and enroll in foundational remedial tutorials.'),
('STU1006', 'Meera Krishnan', 'meera.krishnan@school.edu', 'Grade 10', 'Computer Science',
 61.0, 100, 61, 47.5, 52.0, 6.0, 2.05, 'At Risk', 93.4,
 'Meera requires academic support as attendance has dipped to 61.0% alongside exam marks of 47.5%. Recommended Action: Pair with a faculty mentor for bi-weekly progress reviews, break down weekly assignments into smaller milestones, and review core programming fundamentals.');
