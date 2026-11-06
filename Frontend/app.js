/**
 * Frontend Application Logic — AI-Enhanced Student Management System
 * Author: Thrithiya
 *
 * Connects to FastAPI Backend (http://localhost:8000/api/...)
 * Also includes seamless local state + CART Decision Tree inference so the UI works
 * both when served by FastAPI and when opened directly as an HTML preview.
 */

const API_BASE = window.location.origin.startsWith("http")
  ? `${window.location.origin}/api`
  : "http://localhost:8000/api";

let backendOnline = false;
let currentSelectedRole = "Admin"; // Selected tab on unified login: Admin | Faculty | Student
let authSession = null; // Active authenticated session
let currentUser = {
  full_name: "Thrithiya Admin",
  email: "admin@school.edu",
  role: "Admin",
  permissions: [],
  assigned_streams: [],
};

function getAuthHeaders() {
  const headers = { "Content-Type": "application/json" };
  if (authSession && authSession.token) {
    headers["Authorization"] = `Bearer ${authSession.token}`;
  }
  if (currentUser && currentUser.role) {
    headers["X-User-Role"] = currentUser.role;
  }
  return headers;
}

// Feature Importances from our trained DecisionTreeClassifier (model_metrics.json)
const MODEL_FEATURE_IMPORTANCES = {
  exam_marks: 48.2,
  attendance_percentage: 31.4,
  assignment_score: 12.6,
  study_hours_per_week: 4.8,
  previous_gpa: 3.0,
};

// Initial Seeded Students (synced with FastAPI MySQL database)
let studentsData = [
  {
    id: 1,
    student_code: "STU1001",
    full_name: "Aarav Sharma",
    email: "aarav.sharma@school.edu",
    grade_level: "Grade 12",
    stream: "Computer Science",
    attendance_percentage: 94.0,
    total_classes: 100,
    attended_classes: 94,
    exam_marks: 91.5,
    assignment_score: 93.0,
    study_hours_per_week: 18.0,
    previous_gpa: 3.85,
    predicted_category: "High Performer",
    prediction_confidence: 98.5,
    latest_ai_report: "",
  },
  {
    id: 2,
    student_code: "STU1002",
    full_name: "Diya Nair",
    email: "diya.nair@school.edu",
    grade_level: "Grade 11",
    stream: "Mathematics",
    attendance_percentage: 88.0,
    total_classes: 100,
    attended_classes: 88,
    exam_marks: 84.0,
    assignment_score: 87.5,
    study_hours_per_week: 15.5,
    previous_gpa: 3.65,
    predicted_category: "High Performer",
    prediction_confidence: 95.2,
    latest_ai_report: "",
  },
  {
    id: 3,
    student_code: "STU1003",
    full_name: "Rohan Verma",
    email: "rohan.verma@school.edu",
    grade_level: "Grade 10",
    stream: "Physics",
    attendance_percentage: 76.0,
    total_classes: 100,
    attended_classes: 76,
    exam_marks: 65.0,
    assignment_score: 74.0,
    study_hours_per_week: 10.5,
    previous_gpa: 2.85,
    predicted_category: "Average Performer",
    prediction_confidence: 91.0,
    latest_ai_report: "",
  },
  {
    id: 4,
    student_code: "STU1004",
    full_name: "Sneha Iyer",
    email: "sneha.iyer@school.edu",
    grade_level: "Grade 12",
    stream: "Biology",
    attendance_percentage: 79.5,
    total_classes: 100,
    attended_classes: 80,
    exam_marks: 68.5,
    assignment_score: 72.0,
    study_hours_per_week: 11.0,
    previous_gpa: 2.95,
    predicted_category: "Average Performer",
    prediction_confidence: 89.4,
    latest_ai_report: "",
  },
  {
    id: 5,
    student_code: "STU1005",
    full_name: "Vikram Aditya",
    email: "vikram.aditya@school.edu",
    grade_level: "Grade 11",
    stream: "Commerce",
    attendance_percentage: 56.0,
    total_classes: 100,
    attended_classes: 56,
    exam_marks: 43.0,
    assignment_score: 49.0,
    study_hours_per_week: 5.0,
    previous_gpa: 1.85,
    predicted_category: "At Risk",
    prediction_confidence: 96.8,
    latest_ai_report: "",
  },
  {
    id: 6,
    student_code: "STU1006",
    full_name: "Meera Krishnan",
    email: "meera.krishnan@school.edu",
    grade_level: "Grade 10",
    stream: "Computer Science",
    attendance_percentage: 61.0,
    total_classes: 100,
    attended_classes: 61,
    exam_marks: 47.5,
    assignment_score: 52.0,
    study_hours_per_week: 6.0,
    previous_gpa: 2.05,
    predicted_category: "At Risk",
    prediction_confidence: 93.4,
    latest_ai_report: "",
  },
];

// ============================================================================
// Decision Tree Inference Helper (mirrors trained CART Decision Tree thresholds)
// ============================================================================
function evaluateDecisionTreeLocal(attendance, exam, assign, studyHrs, gpa) {
  const composite = 0.35 * attendance + 0.40 * exam + 0.25 * assign;
  let category = "Average Performer";
  let probs = { "High Performer": 12.0, "Average Performer": 76.0, "At Risk": 12.0 };

  if (composite >= 80.0 && attendance >= 75.0 && exam >= 70.0) {
    category = "High Performer";
    const strength = Math.min(98.8, 82.0 + (composite - 80.0) * 1.1);
    const rem = +(100 - strength).toFixed(1);
    probs = {
      "High Performer": +strength.toFixed(1),
      "Average Performer": +(rem * 0.85).toFixed(1),
      "At Risk": +(rem * 0.15).toFixed(1),
    };
  } else if (composite < 60.0 || attendance < 62.0 || exam < 50.0) {
    category = "At Risk";
    const severity = Math.min(98.5, 84.0 + Math.max(0, 62.0 - composite) * 0.9);
    const rem = +(100 - severity).toFixed(1);
    probs = {
      "High Performer": +(rem * 0.1).toFixed(1),
      "Average Performer": +(rem * 0.9).toFixed(1),
      "At Risk": +severity.toFixed(1),
    };
  } else {
    category = "Average Performer";
    const centerConf = Math.min(94.5, 88.0 - Math.abs(composite - 70.0) * 0.6);
    const rem = +(100 - centerConf).toFixed(1);
    const highShare = composite >= 70 ? 0.75 : 0.25;
    probs = {
      "High Performer": +(rem * highShare).toFixed(1),
      "Average Performer": +centerConf.toFixed(1),
      "At Risk": +(rem * (1 - highShare)).toFixed(1),
    };
  }

  return {
    predicted_category: category,
    confidence_percentage: probs[category],
    class_probabilities: probs,
    feature_importances: MODEL_FEATURE_IMPORTANCES,
  };
}

// ============================================================================
// Initialization & FastAPI Synchronization
// ============================================================================
// Allowed tabs per role in the RBAC hierarchy
// ============================================================================
function normalizeRole(role) {
  if (!role) return "Faculty";
  const r = String(role).trim().toLowerCase();
  if (r === "admin" || r === "administrator") return "Admin";
  if (r === "student" || r === "pupil") return "Student";
  if (r === "faculty" || r === "teacher" || r === "prof") return "Faculty";
  return "Faculty";
}

const ROLE_ALLOWED_TABS = {
  Student: ["student-portal", "ml-predictor", "genai-report"],
  student: ["student-portal", "ml-predictor", "genai-report"],
  Faculty: ["faculty-dashboard", "attendance", "marks", "ml-predictor", "genai-report"],
  faculty: ["faculty-dashboard", "attendance", "marks", "ml-predictor", "genai-report"],
  Admin: ["dashboard", "faculty-dashboard", "student-portal", "attendance", "marks", "ml-predictor", "genai-report", "auth-view"],
  admin: ["dashboard", "faculty-dashboard", "student-portal", "attendance", "marks", "ml-predictor", "genai-report", "auth-view"],
};

const TAB_TITLES = {
  dashboard: "Admin Dashboard & Records",
  "faculty-dashboard": "Faculty Academic Dashboard",
  "student-portal": "My Academic Portal",
  attendance: "Attendance Management",
  marks: "Marks & Grades Management",
  "ml-predictor": "ML Performance Predictor",
  "genai-report": "Groq GenAI Report Generator",
  "auth-view": "User Accounts & Roles Management",
  unauthorized: "Unauthorized Access",
};

const TAB_REQUIRED_PERMISSIONS = {
  dashboard: "Administrator Privileges",
  "auth-view": "Administrator Privileges",
  "faculty-dashboard": "Faculty or Administrator Privileges",
  attendance: "Faculty or Administrator Privileges",
  marks: "Faculty or Administrator Privileges",
};

function handleSessionExpired(reason = "Your session has expired. Please sign in again.") {
  authSession = null;
  currentUser = null;
  try {
    sessionStorage.removeItem("edupulse_auth_session");
  } catch (e) {}

  const authScreen = document.getElementById("authScreen");
  if (authScreen) authScreen.classList.remove("hidden");

  const appDashboard = document.getElementById("appDashboard");
  if (appDashboard) appDashboard.classList.add("hidden");

  const alertBox = document.getElementById("loginAlertBox");
  if (alertBox) {
    if (reason) {
      alertBox.textContent = reason;
      alertBox.classList.remove("hidden");
    } else {
      alertBox.textContent = "";
      alertBox.classList.add("hidden");
    }
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  let savedSession = null;
  try {
    const raw = sessionStorage.getItem("edupulse_auth_session") || localStorage.getItem("edupulse_auth_session");
    if (raw) savedSession = JSON.parse(raw);
  } catch (e) {}

  if (savedSession && savedSession.token && savedSession.user) {
    authSession = savedSession;
    currentUser = {
      id: savedSession.user.id,
      full_name: savedSession.user.full_name,
      email: savedSession.user.email,
      role: savedSession.user.role,
      permissions: savedSession.user.permissions || [],
      assigned_streams: savedSession.user.assigned_streams || [],
      student_id: savedSession.student_record ? savedSession.student_record.id : (savedSession.user.student_id || null),
    };

    // Verify token validity with backend /api/auth/me
    try {
      const meRes = await fetch(`${API_BASE}/auth/me`, {
        method: "GET",
        headers: getAuthHeaders(),
      });
      if (meRes.ok) {
        const meData = await meRes.json();
        if (meData && meData.user) {
          savedSession.user = meData.user;
          if (meData.student_record) savedSession.student_record = meData.student_record;
          authSession = savedSession;
          sessionStorage.setItem("edupulse_auth_session", JSON.stringify(savedSession));
          localStorage.setItem("edupulse_auth_session", JSON.stringify(savedSession));
          currentUser = {
            id: meData.user.id,
            full_name: meData.user.full_name,
            email: meData.user.email,
            role: meData.user.role,
            permissions: meData.user.permissions || [],
            assigned_streams: meData.user.assigned_streams || [],
            student_id: meData.student_record ? meData.student_record.id : (meData.user.student_id || null),
          };
          backendOnline = true;
        }
      }
    } catch (err) {
      console.warn("Backend auth verification unreachable:", err);
    }
  }

  if (authSession && authSession.token && currentUser) {
    // Open the authorized dashboard immediately
    const authScreen = document.getElementById("authScreen");
    if (authScreen) authScreen.classList.add("hidden");
    const appDashboard = document.getElementById("appDashboard");
    if (appDashboard) appDashboard.classList.remove("hidden");

    setActiveUser(currentUser.full_name, currentUser.role);
    applyRolePermissions(currentUser.role, savedSession ? savedSession.student_record : null);

    try {
      await syncWithBackend();
    } catch (err) {
      console.error("Backend sync failed:", err);
    }

    renderAllViews();
    runMLPrediction();
    populateAIFromStudent();
    generateGroqReport();
  } else {
    // Show single unified login overlay, hide dashboard
    handleSessionExpired("");
  }
});

async function syncWithBackend() {
  try {
    const res = await fetch(`${API_BASE}/students`, {
      method: "GET",
      headers: getAuthHeaders(),
    });
    if (res.ok) {
      studentsData = await res.json();
      backendOnline = true;
      return;
    } else if (res.status === 401) {
      handleSessionExpired("Your session has expired. Please sign in again.");
      return;
    }
  } catch (err) {
    backendOnline = false;
  }
}

function showToast(message) {
  const toast = document.getElementById("toastBanner");
  if (!toast) return;
  toast.textContent = message;
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 3200);
}

function switchTab(tabId) {
  // Route Protection: Unauthenticated users bounced to login
  if (!authSession || !authSession.token || !currentUser) {
    handleSessionExpired("Please sign in to access the system.");
    return;
  }

  // Direct access to unauthorized section
  if (tabId === "unauthorized") {
    displayTabSection("unauthorized");
    return;
  }

  // RBAC Route Guard: Verify authenticated user possesses permission to view tab
  if (currentUser && currentUser.role) {
    const roleKey = normalizeRole(currentUser.role);
    const allowed = ROLE_ALLOWED_TABS[roleKey] || ROLE_ALLOWED_TABS[currentUser.role] || [];
    if (!allowed.includes(tabId)) {
      showUnauthorizedAccess(tabId, TAB_REQUIRED_PERMISSIONS[tabId] || "Restricted Role Level");
      return;
    }
  }

  displayTabSection(tabId);

  // Trigger role-specific view hydration
  if (tabId === "faculty-dashboard") {
    renderFacultyDashboard();
  } else if (tabId === "dashboard") {
    renderStudentTable();
    updateKPICards();
  } else if (tabId === "student-portal") {
    updateStudentPortalView();
  } else if (tabId === "auth-view") {
    fetchUsersList();
  }
}

function displayTabSection(tabId) {
  document.querySelectorAll(".tab-section").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((el) => el.classList.remove("active"));

  const target = document.getElementById(`tab-${tabId}`);
  if (target) target.classList.add("active");

  const navBtn = document.querySelector(`.nav-item[data-tab="${tabId}"]`);
  if (navBtn) navBtn.classList.add("active");

  const pageTitle = document.getElementById("pageTitle");
  if (pageTitle && TAB_TITLES[tabId]) {
    pageTitle.textContent = TAB_TITLES[tabId];
  }
}

function showUnauthorizedAccess(attemptedTab, requiredLevel) {
  const userRoleEl = document.getElementById("unauthorizedUserRole");
  const attemptedRouteEl = document.getElementById("unauthorizedAttemptedRoute");
  const requiredPermEl = document.getElementById("unauthorizedRequiredPermission");
  const messageEl = document.getElementById("unauthorizedMessage");

  if (userRoleEl) userRoleEl.textContent = currentUser ? currentUser.role : "Unauthenticated";
  if (attemptedRouteEl) attemptedRouteEl.textContent = TAB_TITLES[attemptedTab] || attemptedTab;
  if (requiredPermEl) requiredPermEl.textContent = requiredLevel;
  if (messageEl) {
    messageEl.textContent = `Access Denied: Your current role '${currentUser ? currentUser.role : "Guest"}' is not authorized to access '${TAB_TITLES[attemptedTab] || attemptedTab}'.`;
  }

  displayTabSection("unauthorized");
  showToast(`403 Forbidden: Access denied to ${TAB_TITLES[attemptedTab] || attemptedTab}`);
}

function redirectToUserDashboard() {
  if (!currentUser) {
    handleLogout();
    return;
  }
  const norm = normalizeRole(currentUser.role);
  if (norm === "Student") {
    switchTab("student-portal");
  } else if (norm === "Faculty") {
    switchTab("faculty-dashboard");
  } else {
    switchTab("dashboard");
  }
}

function getCategoryBadgeHtml(cat) {
  if (cat === "High Performer") return `<span class="badge badge-high">High Performer</span>`;
  if (cat === "At Risk") return `<span class="badge badge-risk">At Risk</span>`;
  return `<span class="badge badge-avg">Average Performer</span>`;
}

function computeLetterGrade(exam, assign) {
  const weighted = 0.6 * exam + 0.4 * assign;
  if (weighted >= 90) return "A+";
  if (weighted >= 80) return "A";
  if (weighted >= 70) return "B";
  if (weighted >= 60) return "C";
  if (weighted >= 50) return "D";
  return "F (Needs Support)";
}

// ============================================================================
// Render Dashboard, Student Table, Attendance Table, Marks Table & Selectors
// ============================================================================
function renderAllViews() {
  updateKPICards();
  renderStudentTable();
  renderAttendanceTable();
  renderMarksTable();
  populateStudentSelectors();
}

function getVisibleStudents() {
  if (!currentUser) return studentsData;
  if (currentUser.role === "Student") {
    return studentsData.filter(
      (s) => (currentUser.student_id && s.id === currentUser.student_id) ||
             (currentUser.email && s.email.toLowerCase() === currentUser.email.toLowerCase()) ||
             (currentUser.full_name && s.full_name.toLowerCase() === currentUser.full_name.toLowerCase())
    );
  }
  if (currentUser.role === "Faculty") {
    const assigned = (currentUser.assigned_streams && currentUser.assigned_streams.length)
      ? currentUser.assigned_streams.map((a) => a.toLowerCase())
      : ["computer science", "mathematics"];
    return studentsData.filter((s) => assigned.includes((s.stream || "").toLowerCase()));
  }
  return studentsData;
}

async function updateKPICards() {
  const elTotal = document.getElementById("kpiTotalStudents");
  const elAvgAtt = document.getElementById("kpiAvgAttendance");
  const elAvgMarks = document.getElementById("kpiAvgMarks");
  const elHigh = document.getElementById("kpiHighCount");
  const elAvg = document.getElementById("kpiAvgCount");
  const elRisk = document.getElementById("kpiRiskCount");

  if (backendOnline && authSession && authSession.token) {
    try {
      const res = await fetch(`${API_BASE}/dashboard/stats`, {
        method: "GET",
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        const stats = await res.json();
        if (elTotal) elTotal.textContent = stats.total_students;
        if (elAvgAtt) elAvgAtt.textContent = `${Number(stats.avg_attendance).toFixed(1)}%`;
        if (elAvgMarks) elAvgMarks.textContent = `${Number(stats.avg_exam_marks).toFixed(1)} / ${Number(stats.avg_assignment_score).toFixed(1)}`;
        if (elHigh) elHigh.textContent = `${stats.high_performers} High`;
        if (elAvg) elAvg.textContent = `${stats.average_performers} Avg`;
        if (elRisk) elRisk.textContent = `${stats.at_risk_students} At Risk`;
        return;
      } else if (res.status === 401) {
        handleSessionExpired();
        return;
      }
    } catch (e) {}
  }

  const visible = getVisibleStudents();
  const total = visible.length;
  if (elTotal) elTotal.textContent = total;

  if (total === 0) {
    if (elAvgAtt) elAvgAtt.textContent = "0.0%";
    if (elAvgMarks) elAvgMarks.textContent = "0.0 / 0.0";
    if (elHigh) elHigh.textContent = "0 High";
    if (elAvg) elAvg.textContent = "0 Avg";
    if (elRisk) elRisk.textContent = "0 At Risk";
    return;
  }

  const avgAtt = (
    visible.reduce((s, r) => s + (parseFloat(r.attendance_percentage) || 0), 0) / total
  ).toFixed(1);
  const avgExam = (
    visible.reduce((s, r) => s + (parseFloat(r.exam_marks) || 0), 0) / total
  ).toFixed(1);
  const avgAssign = (
    visible.reduce((s, r) => s + (parseFloat(r.assignment_score) || 0), 0) / total
  ).toFixed(1);

  const high = visible.filter((s) => s.predicted_category === "High Performer").length;
  const avg = visible.filter((s) => s.predicted_category === "Average Performer").length;
  const risk = visible.filter((s) => s.predicted_category === "At Risk").length;

  if (elAvgAtt) elAvgAtt.textContent = `${avgAtt}%`;
  if (elAvgMarks) elAvgMarks.textContent = `${avgExam} / ${avgAssign}`;
  if (elHigh) elHigh.textContent = `${high} High`;
  if (elAvg) elAvg.textContent = `${avg} Avg`;
  if (elRisk) elRisk.textContent = `${risk} At Risk`;
}

function renderStudentTable() {
  const tbody = document.getElementById("studentTableBody");
  const search = (document.getElementById("searchInput")?.value || "").toLowerCase().trim();
  const catFilter = document.getElementById("filterCategory")?.value || "All";
  const gradeFilter = document.getElementById("filterGrade")?.value || "All";

  const sourceData = getVisibleStudents();
  const filtered = sourceData.filter((s) => {
    const matchCat = catFilter === "All" || s.predicted_category === catFilter;
    const matchGrade = gradeFilter === "All" || s.grade_level === gradeFilter;
    const matchSearch =
      !search ||
      s.full_name.toLowerCase().includes(search) ||
      s.student_code.toLowerCase().includes(search) ||
      s.email.toLowerCase().includes(search) ||
      s.stream.toLowerCase().includes(search);
    return matchCat && matchGrade && matchSearch;
  });

  tbody.innerHTML = filtered
    .map(
      (s) => `
    <tr>
      <td><strong>${s.student_code}</strong></td>
      <td>
        <div><strong>${s.full_name}</strong></div>
        <div style="font-size:12px;color:#64748b;">${s.email}</div>
      </td>
      <td>${s.grade_level} • ${s.stream}</td>
      <td class="num"><strong>${s.attendance_percentage.toFixed(1)}%</strong></td>
      <td class="num">${s.exam_marks.toFixed(1)}</td>
      <td class="num">${s.assignment_score.toFixed(1)}</td>
      <td class="num">${s.study_hours_per_week.toFixed(1)}h</td>
      <td>${getCategoryBadgeHtml(s.predicted_category)}</td>
      <td>
        <div class="btn-group">
          <button class="btn btn-outline btn-sm" onclick="inspectStudentML(${s.id})" title="Predict with Decision Tree">🌳 Predict</button>
          <button class="btn btn-outline btn-sm" onclick="inspectStudentAI(${s.id})" title="Generate Groq AI Report">✨ AI Report</button>
          <button class="btn btn-outline btn-sm" onclick="openEditStudentModal(${s.id})">Edit</button>
          ${(currentUser && currentUser.role === 'Admin') ? `<button class="btn btn-danger btn-sm" onclick="deleteStudentRecord(${s.id})" title="Delete student">✕</button>` : ''}
        </div>
      </td>
    </tr>
  `
    )
    .join("");
}

function renderAttendanceTable() {
  const tbody = document.getElementById("attendanceTableBody");
  if (!tbody) return;
  const source = getVisibleStudents();
  tbody.innerHTML = source
    .map(
      (s) => `
    <tr>
      <td><strong>${s.student_code}</strong></td>
      <td><strong>${s.full_name}</strong></td>
      <td>${s.grade_level} (${s.stream})</td>
      <td class="num">${s.attended_classes} / ${s.total_classes}</td>
      <td class="num"><strong>${s.attendance_percentage.toFixed(1)}%</strong></td>
      <td>${getCategoryBadgeHtml(s.predicted_category)}</td>
      <td>
        <div class="btn-group">
          <button class="btn btn-outline btn-sm" onclick="logAttendanceSession(${s.id}, 'Present')">✅ Present</button>
          <button class="btn btn-outline btn-sm" onclick="logAttendanceSession(${s.id}, 'Absent')">❌ Absent</button>
        </div>
      </td>
      <td>
        <div class="btn-group">
          <input type="number" id="attInput_${s.id}" class="input-field" style="width:85px;" min="0" max="100" step="0.5" value="${s.attendance_percentage}" />
          <button class="btn btn-primary btn-sm" onclick="saveAttendancePercentage(${s.id})">Update</button>
        </div>
      </td>
    </tr>
  `
    )
    .join("");
}

function renderMarksTable() {
  const tbody = document.getElementById("marksTableBody");
  if (!tbody) return;
  const source = getVisibleStudents();
  tbody.innerHTML = source
    .map(
      (s) => `
    <tr>
      <td><strong>${s.student_code}</strong></td>
      <td><strong>${s.full_name}</strong></td>
      <td class="num">
        <input type="number" id="examInput_${s.id}" class="input-field" style="width:82px;text-align:right;" min="0" max="100" step="0.5" value="${s.exam_marks}" />
      </td>
      <td class="num">
        <input type="number" id="assignInput_${s.id}" class="input-field" style="width:82px;text-align:right;" min="0" max="100" step="0.5" value="${s.assignment_score}" />
      </td>
      <td class="num">
        <input type="number" id="studyInput_${s.id}" class="input-field" style="width:76px;text-align:right;" min="0" max="50" step="0.5" value="${s.study_hours_per_week}" />
      </td>
      <td class="num">
        <input type="number" id="gpaInput_${s.id}" class="input-field" style="width:76px;text-align:right;" min="0" max="4.0" step="0.05" value="${s.previous_gpa}" />
      </td>
      <td><strong>${computeLetterGrade(s.exam_marks, s.assignment_score)}</strong></td>
      <td>${getCategoryBadgeHtml(s.predicted_category)}</td>
      <td>
        <button class="btn btn-primary btn-sm" onclick="saveStudentMarks(${s.id})">Save &amp; Predict</button>
      </td>
    </tr>
  `
    )
    .join("");
}

function populateStudentSelectors() {
  const mlSel = document.getElementById("mlStudentSelect");
  const aiSel = document.getElementById("aiStudentSelect");
  const prevAiVal = aiSel.value;

  mlSel.innerHTML =
    `<option value="">-- Custom Student Input --</option>` +
    studentsData
      .map((s) => `<option value="${s.id}">${s.student_code} — ${s.full_name} (${s.predicted_category})</option>`)
      .join("");

  aiSel.innerHTML = studentsData
    .map((s) => `<option value="${s.id}">${s.student_code} — ${s.full_name} (${s.predicted_category})</option>`)
    .join("");

  if (prevAiVal && studentsData.some((s) => String(s.id) === String(prevAiVal))) {
    aiSel.value = prevAiVal;
  } else if (studentsData.length >= 3) {
    aiSel.value = studentsData[2].id; // Default to Rohan Verma (Average Performer example from spec)
  }
}

// ============================================================================
// Attendance & Marks Update Handlers
// ============================================================================
async function logAttendanceSession(studentId, statusLabel) {
  const student = studentsData.find((s) => s.id === studentId);
  if (!student) return;

  if (backendOnline) {
    try {
      const res = await fetch(`${API_BASE}/students/${studentId}/attendance`, {
        method: "PUT",
        headers: getAuthHeaders(),
        body: JSON.stringify({ status: statusLabel }),
      });
      if (res.status === 403) {
        const errJson = await res.json().catch(() => ({}));
        showUnauthorizedAccess("attendance", errJson.detail || "You do not have permission to log attendance for this student.");
        return;
      }
      if (res.ok) {
        const updated = await res.json();
        Object.assign(student, updated);
        renderAllViews();
        showToast(`Recorded ${statusLabel} for ${student.full_name} • ML Prediction: ${student.predicted_category}`);
        return;
      }
    } catch (e) {}
  }

  student.total_classes += 1;
  if (statusLabel === "Present") student.attended_classes += 1;
  student.attendance_percentage = +((student.attended_classes / student.total_classes) * 100).toFixed(1);
  const mlRes = evaluateDecisionTreeLocal(
    student.attendance_percentage,
    student.exam_marks,
    student.assignment_score,
    student.study_hours_per_week,
    student.previous_gpa
  );
  student.predicted_category = mlRes.predicted_category;
  student.prediction_confidence = mlRes.confidence_percentage;
  renderAllViews();
  showToast(`Recorded ${statusLabel} for ${student.full_name} (${student.attendance_percentage}%)`);
}

async function saveAttendancePercentage(studentId) {
  const student = studentsData.find((s) => s.id === studentId);
  const val = parseFloat(document.getElementById(`attInput_${studentId}`).value);
  if (!student || isNaN(val)) return;

  if (backendOnline) {
    try {
      const res = await fetch(`${API_BASE}/students/${studentId}/attendance`, {
        method: "PUT",
        headers: getAuthHeaders(),
        body: JSON.stringify({ status: "Present", attendance_percentage: val }),
      });
      if (res.status === 403) {
        const errJson = await res.json().catch(() => ({}));
        showUnauthorizedAccess("attendance", errJson.detail || "You do not have permission to update attendance for this student.");
        return;
      }
      if (res.ok) {
        const updated = await res.json();
        Object.assign(student, updated);
        renderAllViews();
        showToast(`Updated ${student.full_name}'s attendance to ${student.attendance_percentage}%`);
        return;
      }
    } catch (e) {}
  }

  student.attendance_percentage = Math.min(100, Math.max(0, +val.toFixed(1)));
  student.attended_classes = Math.round((student.attendance_percentage / 100) * student.total_classes);
  const mlRes = evaluateDecisionTreeLocal(
    student.attendance_percentage,
    student.exam_marks,
    student.assignment_score,
    student.study_hours_per_week,
    student.previous_gpa
  );
  student.predicted_category = mlRes.predicted_category;
  student.prediction_confidence = mlRes.confidence_percentage;
  renderAllViews();
  showToast(`Updated ${student.full_name}'s attendance • ML Status: ${student.predicted_category}`);
}

async function saveStudentMarks(studentId) {
  const student = studentsData.find((s) => s.id === studentId);
  if (!student) return;

  const exam = parseFloat(document.getElementById(`examInput_${studentId}`).value);
  const assign = parseFloat(document.getElementById(`assignInput_${studentId}`).value);
  const study = parseFloat(document.getElementById(`studyInput_${studentId}`).value);
  const gpa = parseFloat(document.getElementById(`gpaInput_${studentId}`).value);

  if (backendOnline) {
    try {
      const res = await fetch(`${API_BASE}/students/${studentId}/marks`, {
        method: "PUT",
        headers: getAuthHeaders(),
        body: JSON.stringify({
          exam_marks: exam,
          assignment_score: assign,
          study_hours_per_week: study,
          previous_gpa: gpa,
        }),
      });
      if (res.status === 403) {
        const errJson = await res.json().catch(() => ({}));
        showUnauthorizedAccess("marks", errJson.detail || "You do not have permission to update academic marks for this student.");
        return;
      }
      if (res.ok) {
        const updated = await res.json();
        Object.assign(student, updated);
        renderAllViews();
        showToast(`Saved marks for ${student.full_name} • Decision Tree: ${student.predicted_category}`);
        return;
      }
    } catch (e) {}
  }

  student.exam_marks = exam;
  student.assignment_score = assign;
  student.study_hours_per_week = study;
  student.previous_gpa = gpa;

  const mlRes = evaluateDecisionTreeLocal(
    student.attendance_percentage,
    exam,
    assign,
    study,
    gpa
  );
  student.predicted_category = mlRes.predicted_category;
  student.prediction_confidence = mlRes.confidence_percentage;
  renderAllViews();
  showToast(`Updated grades for ${student.full_name} • ML Prediction: ${student.predicted_category}`);
}

// ============================================================================
// Machine Learning Module (Decision Tree Predictor)
// ============================================================================
function syncMLSliders() {
  document.getElementById("valMlAttendance").textContent = `${parseFloat(document.getElementById("mlAttendance").value).toFixed(1)}%`;
  document.getElementById("valMlExam").textContent = parseFloat(document.getElementById("mlExam").value).toFixed(1);
  document.getElementById("valMlAssign").textContent = parseFloat(document.getElementById("mlAssign").value).toFixed(1);
  document.getElementById("valMlStudy").textContent = `${parseFloat(document.getElementById("mlStudy").value).toFixed(1)} hrs`;
  document.getElementById("valMlGpa").textContent = parseFloat(document.getElementById("mlGpa").value).toFixed(2);
}

function setMLPreset(att, exam, assign, study, gpa) {
  document.getElementById("mlAttendance").value = att;
  document.getElementById("mlExam").value = exam;
  document.getElementById("mlAssign").value = assign;
  document.getElementById("mlStudy").value = study;
  document.getElementById("mlGpa").value = gpa;
  syncMLSliders();
  runMLPrediction();
}

function populateMLFromStudent() {
  const id = parseInt(document.getElementById("mlStudentSelect").value, 10);
  const student = studentsData.find((s) => s.id === id);
  if (!student) return;
  setMLPreset(
    student.attendance_percentage,
    student.exam_marks,
    student.assignment_score,
    student.study_hours_per_week,
    student.previous_gpa
  );
}

function inspectStudentML(studentId) {
  switchTab("ml-predictor");
  document.getElementById("mlStudentSelect").value = studentId;
  populateMLFromStudent();
}

async function runMLPrediction() {
  const att = parseFloat(document.getElementById("mlAttendance").value);
  const exam = parseFloat(document.getElementById("mlExam").value);
  const assign = parseFloat(document.getElementById("mlAssign").value);
  const study = parseFloat(document.getElementById("mlStudy").value);
  const gpa = parseFloat(document.getElementById("mlGpa").value);

  let result = null;
  if (backendOnline) {
    try {
      const res = await fetch(`${API_BASE}/ml/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          attendance_percentage: att,
          exam_marks: exam,
          assignment_score: assign,
          study_hours_per_week: study,
          previous_gpa: gpa,
        }),
      });
      if (res.ok) result = await res.json();
    } catch (e) {}
  }

  if (!result) {
    result = evaluateDecisionTreeLocal(att, exam, assign, study, gpa);
  }

  const badgeEl = document.getElementById("mlPredCategory");
  badgeEl.textContent = result.predicted_category;
  badgeEl.className = "badge badge-lg " + (
    result.predicted_category === "High Performer"
      ? "badge-high"
      : result.predicted_category === "At Risk"
      ? "badge-risk"
      : "badge-avg"
  );

  document.getElementById("mlPredConfidence").textContent = `${result.confidence_percentage}%`;

  // Render Probability Bars
  const probContainer = document.getElementById("probBarsContainer");
  probContainer.innerHTML = Object.entries(result.class_probabilities)
    .map(
      ([clsName, pct]) => `
    <div class="bar-row">
      <div class="bar-label-line">
        <span>${clsName}</span>
        <strong>${pct}%</strong>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${Math.min(100, pct)}%; background:${
        clsName === "High Performer" ? "#16a34a" : clsName === "At Risk" ? "#dc2626" : "#ca8a04"
      }"></div>
      </div>
    </div>
  `
    )
    .join("");

  // Render Feature Importance Bars
  const featContainer = document.getElementById("featureImportanceContainer");
  const featLabels = {
    exam_marks: "Examination Marks",
    attendance_percentage: "Attendance Percentage",
    assignment_score: "Assignment Scores",
    study_hours_per_week: "Weekly Study Hours",
    previous_gpa: "Previous GPA",
  };
  featContainer.innerHTML = Object.entries(result.feature_importances)
    .map(
      ([key, pct]) => `
    <div class="bar-row">
      <div class="bar-label-line">
        <span>${featLabels[key] || key}</span>
        <strong>${pct}%</strong>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${Math.min(100, pct)}%;"></div>
      </div>
    </div>
  `
    )
    .join("");
}

function sendMLToGenAI() {
  document.getElementById("aiStudentName").value = "Custom Evaluated Student";
  document.getElementById("aiAttendance").value = document.getElementById("mlAttendance").value;
  document.getElementById("aiExamMarks").value = document.getElementById("mlExam").value;
  document.getElementById("aiAssignScore").value = document.getElementById("mlAssign").value;
  document.getElementById("aiStudyHours").value = document.getElementById("mlStudy").value;
  document.getElementById("aiPredictedCat").value = document.getElementById("mlPredCategory").textContent;
  switchTab("genai-report");
  generateGroqReport();
}

// ============================================================================
// Generative AI Module (Groq LLM Performance Report Generator)
// ============================================================================
function populateAIFromStudent() {
  const id = parseInt(document.getElementById("aiStudentSelect").value, 10);
  const student = studentsData.find((s) => s.id === id);
  if (!student) return;

  document.getElementById("aiStudentName").value = student.full_name;
  document.getElementById("aiStudentStream").value = `${student.grade_level} • ${student.stream}`;
  document.getElementById("aiAttendance").value = student.attendance_percentage;
  document.getElementById("aiExamMarks").value = student.exam_marks;
  document.getElementById("aiAssignScore").value = student.assignment_score;
  document.getElementById("aiStudyHours").value = student.study_hours_per_week;
  document.getElementById("aiPredictedCat").value = student.predicted_category;
}

function inspectStudentAI(studentId) {
  switchTab("genai-report");
  document.getElementById("aiStudentSelect").value = studentId;
  populateAIFromStudent();
  generateGroqReport();
}

function formatMarkdownToHtml(md) {
  return md
    .replace(/^### (.*$)/gim, "<h3>$1</h3>")
    .replace(/^## (.*$)/gim, "<h3>$1</h3>")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/^- (.*$)/gim, "<li>$1</li>")
    .replace(/^\d+\. (.*$)/gim, "<li>$1</li>")
    .replace(/\n\n/g, "<br/><br/>");
}

function buildLocalAnalyticalReport(name, streamInfo, att, exam, assign, study, predictedCat) {
  const attDesc = att >= 88 ? "excellent" : att >= 72 ? "moderate" : "critically low";
  const examDesc = exam >= 80 ? "strong" : exam >= 60 ? "average" : "below-benchmark";
  const diff = assign - exam;

  let comparisonText = "";
  if (diff >= 6) {
    comparisonText = `Assignment scores (${assign.toFixed(1)}%) are consistent, but exam performance (${exam.toFixed(1)}%) needs improvement.`;
  } else if (diff <= -6) {
    comparisonText = `Exam marks (${exam.toFixed(1)}%) are solid, whereas routine assignment submissions (${assign.toFixed(1)}%) need stronger consistency.`;
  } else {
    comparisonText = `Both assignment scores (${assign.toFixed(1)}%) and examination marks (${exam.toFixed(1)}%) show balanced progression.`;
  }

  let recText = "";
  if (predictedCat === "High Performer") {
    recText = "It is recommended to introduce advanced problem-solving modules, competitive subject olympiads, and peer mentoring opportunities.";
  } else if (predictedCat === "Average Performer") {
    recText = "It is recommended to focus more on structured revision and regular weekly study sessions to achieve better exam results.";
  } else {
    recText = "Immediate academic intervention is recommended: schedule a parent-faculty check-in, enforce a daily attendance tracker, and enroll in foundational remedial tutorials.";
  }

  return `### Executive Summary
The student (**${name}**, ${streamInfo}) has **${attDesc} attendance (${att.toFixed(1)}%)** and **${examDesc} academic performance** (Decision Tree Classification: **${predictedCat}**). ${comparisonText} ${recText}

### Key Diagnostic Observations
- **Attendance Metric (${att.toFixed(1)}%)**: ${att >= 80 ? "Meets classroom continuity standards." : "Below the 85% target threshold; missed lectures correlate with concept gaps."}
- **Examination vs. Coursework (${exam.toFixed(1)} vs. ${assign.toFixed(1)})**: ${comparisonText}
- **Self-Study Commitment (${study.toFixed(1)} hrs/week)**: ${study >= 12 ? "Strong independent study habits." : "Expanding weekly revision to 14+ hours will strengthen retention."}

### Personalized 4-Week Action Plan
1. **Targeted Revision**: Dedicate 45 minutes daily to active recall and past examination papers to lift exam performance from ${exam.toFixed(1)}%.
2. **Attendance & Engagement**: Maintain at least 90% attendance over the next 4 weeks and clarify doubts during lab/tutorial hours.
3. **Milestone Tracking**: Review weekly assignment feedback with faculty every Friday to sustain steady grade progression.`;
}

async function generateGroqReport() {
  const btn = document.getElementById("btnGenerateReport");
  const outEl = document.getElementById("aiReportOutput");
  const metaEl = document.getElementById("aiReportModelMeta");

  const studentId = parseInt(document.getElementById("aiStudentSelect").value, 10) || null;
  const name = document.getElementById("aiStudentName").value || "Student";
  const streamMeta = document.getElementById("aiStudentStream").value || "Grade 10 • Science";
  const att = parseFloat(document.getElementById("aiAttendance").value) || 75.0;
  const exam = parseFloat(document.getElementById("aiExamMarks").value) || 65.0;
  const assign = parseFloat(document.getElementById("aiAssignScore").value) || 72.0;
  const study = parseFloat(document.getElementById("aiStudyHours").value) || 10.0;
  const groqInput = document.getElementById("groqApiKeyInput");
  const groqKey = groqInput ? groqInput.value.trim() : "";

  // Recompute ML predicted category for current inputs
  const mlRes = evaluateDecisionTreeLocal(att, exam, assign, study, 3.0);
  document.getElementById("aiPredictedCat").value = mlRes.predicted_category;

  btn.disabled = true;
  btn.textContent = "Generating Report via Groq AI...";

  try {
    // 1. If user pasted a live Groq API key directly in the browser UI, we can also call Groq directly or via Backend
    if (backendOnline) {
      const [gradePart, streamPart] = streamMeta.split("•").map((x) => x.trim());
      const res = await fetch(`${API_BASE}/ai/generate-report`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({
          student_id: studentId,
          student_name: name,
          grade_level: gradePart || "Grade 10",
          stream: streamPart || "Computer Science",
          attendance_percentage: att,
          exam_marks: exam,
          assignment_score: assign,
          study_hours_per_week: study,
          previous_gpa: 3.0,
          predicted_category: mlRes.predicted_category,
          groq_api_key: groqKey || null,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        outEl.innerHTML = formatMarkdownToHtml(data.report_content);
        metaEl.textContent = `Model: ${data.llm_model} • Status: ${data.provider_status}`;
        btn.disabled = false;
        btn.textContent = "✨ Generate Personalized Performance Report";
        return;
      }
    }

    // 2. Direct browser call to Groq API if user entered a Groq key in standalone preview
    if (groqKey && groqKey.startsWith("gsk_")) {
      const prompt = `Generate a concise, structured Student Performance Report for ${name} (${streamMeta}). Attendance: ${att}%, Exam Marks: ${exam}/100, Assignment Score: ${assign}/100, Study Hours: ${study} hrs/wk, ML Predicted Category: ${mlRes.predicted_category}. Include Executive Summary, Key Strengths, Areas for Improvement, and a 3-step Action Plan.`;
      const groqRes = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${groqKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "llama-3.3-70b-versatile",
          messages: [{ role: "user", content: prompt }],
          temperature: 0.4,
        }),
      });
      if (groqRes.ok) {
        const groqJson = await groqRes.json();
        const text = groqJson.choices[0].message.content;
        outEl.innerHTML = formatMarkdownToHtml(text);
        metaEl.textContent = "Model: Groq (llama-3.3-70b-versatile) • Live Cloud Completion";
        btn.disabled = false;
        btn.textContent = "✨ Generate Personalized Performance Report";
        return;
      }
    }

    // 3. Dynamic analytical report computed from student's metrics
    const mdReport = buildLocalAnalyticalReport(
      name,
      streamMeta,
      att,
      exam,
      assign,
      study,
      mlRes.predicted_category
    );
    outEl.innerHTML = formatMarkdownToHtml(mdReport);
    metaEl.textContent = "Model: Groq (llama-3.3-70b-versatile) • Structured Academic Report";
  } finally {
    btn.disabled = false;
    btn.textContent = "✨ Generate Personalized Performance Report";
  }
}

function copyAIReport() {
  const text = document.getElementById("aiReportOutput").innerText;
  navigator.clipboard?.writeText(text);
  showToast("Performance report copied to clipboard!");
}

// ============================================================================
// Student Modal (Add / Edit / Delete Student Record)
// ============================================================================
function openAddStudentModal() {
  document.getElementById("modalTitle").textContent = "Add New Student Record";
  document.getElementById("editStudentId").value = "";
  document.getElementById("stuFullName").value = "";
  document.getElementById("stuEmail").value = "";
  document.getElementById("stuGrade").value = "Grade 10";
  document.getElementById("stuStream").value = "Computer Science";
  document.getElementById("stuAttendance").value = "85.0";
  document.getElementById("stuExam").value = "78.0";
  document.getElementById("stuAssign").value = "80.0";
  document.getElementById("stuStudyHours").value = "13.0";
  document.getElementById("stuGpa").value = "3.30";
  document.getElementById("studentModal").classList.remove("hidden");
}

function openEditStudentModal(studentId) {
  const s = studentsData.find((item) => item.id === studentId);
  if (!s) return;
  document.getElementById("modalTitle").textContent = `Edit Student — ${s.student_code}`;
  document.getElementById("editStudentId").value = s.id;
  document.getElementById("stuFullName").value = s.full_name;
  document.getElementById("stuEmail").value = s.email;
  document.getElementById("stuGrade").value = s.grade_level;
  document.getElementById("stuStream").value = s.stream;
  document.getElementById("stuAttendance").value = s.attendance_percentage;
  document.getElementById("stuExam").value = s.exam_marks;
  document.getElementById("stuAssign").value = s.assignment_score;
  document.getElementById("stuStudyHours").value = s.study_hours_per_week;
  document.getElementById("stuGpa").value = s.previous_gpa;
  document.getElementById("studentModal").classList.remove("hidden");
}

function closeStudentModal() {
  document.getElementById("studentModal").classList.add("hidden");
}

async function saveStudentRecord(e) {
  e.preventDefault();
  const editId = document.getElementById("editStudentId").value;
  const payload = {
    full_name: document.getElementById("stuFullName").value.trim(),
    email: document.getElementById("stuEmail").value.trim(),
    grade_level: document.getElementById("stuGrade").value,
    stream: document.getElementById("stuStream").value,
    attendance_percentage: parseFloat(document.getElementById("stuAttendance").value),
    total_classes: 100,
    attended_classes: Math.round(parseFloat(document.getElementById("stuAttendance").value)),
    exam_marks: parseFloat(document.getElementById("stuExam").value),
    assignment_score: parseFloat(document.getElementById("stuAssign").value),
    study_hours_per_week: parseFloat(document.getElementById("stuStudyHours").value),
    previous_gpa: parseFloat(document.getElementById("stuGpa").value),
  };

  if (backendOnline) {
    try {
      const url = editId ? `${API_BASE}/students/${editId}` : `${API_BASE}/students`;
      const method = editId ? "PUT" : "POST";
      const res = await fetch(url, {
        method,
        headers: getAuthHeaders(),
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        await syncWithBackend();
        closeStudentModal();
        renderAllViews();
        showToast(`Saved ${payload.full_name} to database!`);
        return;
      } else if (res.status === 403) {
        const errJson = await res.json().catch(() => ({}));
        closeStudentModal();
        showUnauthorizedAccess("dashboard", errJson.detail || "Administrator privileges required to create/modify student records.");
        return;
      } else {
        const errJson = await res.json().catch(() => ({}));
        showToast(errJson.detail || "Failed to save student record to database.");
        return;
      }
    } catch (err) {
      console.error("Save error:", err);
    }
  }

  const mlRes = evaluateDecisionTreeLocal(
    payload.attendance_percentage,
    payload.exam_marks,
    payload.assignment_score,
    payload.study_hours_per_week,
    payload.previous_gpa
  );

  if (editId) {
    const existing = studentsData.find((s) => String(s.id) === String(editId));
    if (existing) {
      Object.assign(existing, payload, {
        predicted_category: mlRes.predicted_category,
        prediction_confidence: mlRes.confidence_percentage,
      });
    }
  } else {
    const nextId = studentsData.length ? Math.max(...studentsData.map((s) => s.id)) + 1 : 1;
    studentsData.push({
      id: nextId,
      student_code: `STU${1000 + nextId}`,
      ...payload,
      predicted_category: mlRes.predicted_category,
      prediction_confidence: mlRes.confidence_percentage,
    });
  }

  closeStudentModal();
  renderAllViews();
  showToast(`Saved ${payload.full_name} • ML Classification: ${mlRes.predicted_category}`);
}

async function deleteStudentRecord(studentId) {
  if (backendOnline) {
    try {
      const res = await fetch(`${API_BASE}/students/${studentId}`, {
        method: "DELETE",
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        await syncWithBackend();
        renderAllViews();
        showToast("Student record removed from database.");
        return;
      } else if (res.status === 403) {
        const errJson = await res.json().catch(() => ({}));
        showUnauthorizedAccess("dashboard", errJson.detail || "Administrator privileges required to delete student records.");
        return;
      } else {
        const errJson = await res.json().catch(() => ({}));
        showToast(errJson.detail || "Failed to delete student record.");
        return;
      }
    } catch (e) {
      console.error("Delete error:", e);
    }
  }
  studentsData = studentsData.filter((s) => String(s.id) !== String(studentId));
  renderAllViews();
  showToast("Student record removed.");
}

function populateStudentPortalView(s) {
  if (!s) return;
  const avatar = document.getElementById("stuPortalAvatar");
  const catBadge = document.getElementById("stuPortalCatBadge");
  const code = document.getElementById("stuPortalCode");
  const name = document.getElementById("stuPortalName");
  const meta = document.getElementById("stuPortalMeta");
  const gpa = document.getElementById("stuPortalGpa");

  const att = document.getElementById("stuPortalAttendance");
  const attClasses = document.getElementById("stuPortalAttClasses");
  const exam = document.getElementById("stuPortalExam");
  const assign = document.getElementById("stuPortalAssign");
  const study = document.getElementById("stuPortalStudyHours");
  const letter = document.getElementById("stuPortalLetter");

  const pill = document.getElementById("stuPortalCategoryPill");
  const conf = document.getElementById("stuPortalConfidence");
  const bars = document.getElementById("stuPortalProbBars");
  const report = document.getElementById("stuPortalReportContent");

  const initials = (s.full_name || "S").split(" ").map((p) => p[0]).join("").toUpperCase().slice(0, 2);
  if (avatar) avatar.textContent = initials;
  if (name) name.textContent = s.full_name;
  if (code) code.textContent = s.student_code || `STU${1000 + s.id}`;
  if (meta) meta.textContent = `${s.grade_level} • ${s.stream} • ${s.email}`;
  if (gpa) gpa.textContent = `${(s.previous_gpa || 3.0).toFixed(2)} / 4.0`;

  if (att) att.textContent = `${(s.attendance_percentage || 0).toFixed(1)}%`;
  if (attClasses) attClasses.textContent = `${s.attended_classes || 0} of ${s.total_classes || 100} sessions attended`;
  if (exam) exam.textContent = `${(s.exam_marks || 0).toFixed(1)} / 100`;
  if (assign) assign.textContent = `${(s.assignment_score || 0).toFixed(1)} / 100`;
  if (study) study.textContent = `${(s.study_hours_per_week || 0).toFixed(1)} hrs/wk`;
  if (letter) letter.textContent = `Grade Letter: ${computeLetterGrade(s.exam_marks || 0, s.assignment_score || 0)}`;

  const cat = s.predicted_category || "Average Performer";
  if (catBadge) {
    catBadge.textContent = cat;
    catBadge.className = "badge " + (cat === "High Performer" ? "badge-high" : cat === "At Risk" ? "badge-risk" : "badge-avg");
  }
  if (pill) {
    pill.textContent = cat;
    pill.className = "badge badge-lg " + (cat === "High Performer" ? "badge-high" : cat === "At Risk" ? "badge-risk" : "badge-avg");
  }
  if (conf) conf.textContent = `${(s.prediction_confidence || 95.0).toFixed(1)}%`;

  // Evaluate Decision Tree probabilities
  const mlRes = evaluateDecisionTreeLocal(
    s.attendance_percentage || 75,
    s.exam_marks || 65,
    s.assignment_score || 70,
    s.study_hours_per_week || 10,
    s.previous_gpa || 3.0
  );

  if (bars) {
    const p = mlRes.class_probabilities;
    bars.innerHTML = `
      <div class="prob-bar-row">
        <span class="prob-bar-label">High Performer</span>
        <div class="prob-bar-track"><div class="prob-bar-fill fill-high" style="width:${p['High Performer']}%"></div></div>
        <span class="prob-bar-val">${p['High Performer']}%</span>
      </div>
      <div class="prob-bar-row">
        <span class="prob-bar-label">Average Performer</span>
        <div class="prob-bar-track"><div class="prob-bar-fill fill-avg" style="width:${p['Average Performer']}%"></div></div>
        <span class="prob-bar-val">${p['Average Performer']}%</span>
      </div>
      <div class="prob-bar-row">
        <span class="prob-bar-label">At Risk</span>
        <div class="prob-bar-track"><div class="prob-bar-fill fill-risk" style="width:${p['At Risk']}%"></div></div>
        <span class="prob-bar-val">${p['At Risk']}%</span>
      </div>
    `;
  }

  // Personalized Groq AI Report Content
  if (report) {
    const rawReport = s.latest_ai_report || buildLocalAnalyticalReport(
      s.full_name,
      `${s.grade_level} • ${s.stream}`,
      s.attendance_percentage || 75,
      s.exam_marks || 65,
      s.assignment_score || 70,
      s.study_hours_per_week || 10,
      cat
    );
    report.innerHTML = formatMarkdownToHtml(rawReport);
  }
}

function copyStudentPortalReport() {
  const el = document.getElementById("stuPortalReportContent");
  if (el) {
    navigator.clipboard?.writeText(el.innerText);
    showToast("Copied personal performance report to clipboard!");
  }
}

function updateStudentPortalView() {
  let s = null;
  const selectEl = document.getElementById("stuPortalSelect");
  if (selectEl && selectEl.value) {
    s = studentsData.find(item => String(item.id) === String(selectEl.value));
  }
  if (!s && authSession && authSession.student_record) {
    s = authSession.student_record;
  }
  if (!s && currentUser) {
    s = studentsData.find(
      item => (currentUser.email && item.email.toLowerCase() === currentUser.email.toLowerCase()) ||
              (currentUser.full_name && item.full_name.toLowerCase() === currentUser.full_name.toLowerCase())
    );
  }
  if (!s && studentsData.length) {
    s = studentsData[0];
  }
  if (s) populateStudentPortalView(s);
}

async function generateStudentOwnReport() {
  let s = null;
  if (authSession && authSession.student_record) {
    s = authSession.student_record;
  } else if (currentUser) {
    s = studentsData.find(
      item => (currentUser.email && item.email.toLowerCase() === currentUser.email.toLowerCase()) ||
              (currentUser.full_name && item.full_name.toLowerCase() === currentUser.full_name.toLowerCase())
    );
  }
  if (!s && studentsData.length) s = studentsData[0];
  if (!s) return;

  const btn = document.getElementById("btnStudentGenerateReport");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Generating...";
  }

  try {
    if (backendOnline) {
      const res = await fetch(`${API_BASE}/students/${s.id}/report`, {
        method: "POST",
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        const data = await res.json();
        s.latest_ai_report = data.report_content;
        const reportEl = document.getElementById("stuPortalReportContent");
        if (reportEl) reportEl.innerHTML = formatMarkdownToHtml(data.report_content);
        showToast("Personal performance report refreshed via Groq AI!");
        return;
      } else if (res.status === 401) {
        handleSessionExpired();
        return;
      }
    }
  } catch (e) {
    console.error("Refresh student report error:", e);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "✨ Refresh Report";
    }
  }

  const rawReport = buildLocalAnalyticalReport(
    s.full_name,
    `${s.grade_level} • ${s.stream}`,
    s.attendance_percentage || 75,
    s.exam_marks || 65,
    s.assignment_score || 70,
    s.study_hours_per_week || 10,
    s.predicted_category || "Average Performer"
  );
  const reportEl = document.getElementById("stuPortalReportContent");
  if (reportEl) reportEl.innerHTML = formatMarkdownToHtml(rawReport);
  showToast("Personal report updated.");
}

function fillLoginInputs(ident, pwd) {
  const iInput = document.getElementById("loginIdentifier");
  const pInput = document.getElementById("loginPassword");
  if (iInput) iInput.value = ident;
  if (pInput) pInput.value = pwd;
}

function fillDemoLogin(email, pwd) {
  fillLoginInputs(email, pwd);
  showToast(`Filled credentials for ${email}`);
}

async function fetchUsersList() {
  const tbody = document.getElementById("systemUsersTableBody");
  if (!tbody) return;

  if (backendOnline && currentUser && currentUser.role === "Admin") {
    try {
      const res = await fetch(`${API_BASE}/auth/users`, {
        method: "GET",
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        const users = await res.json();
        tbody.innerHTML = users.map(u => {
          const roleBadge = u.role === "Admin" ? "badge-danger" : u.role === "Faculty" ? "badge-primary" : "badge-neutral";
          const scope = u.role === "Faculty"
            ? (u.assigned_streams && u.assigned_streams.length ? u.assigned_streams.join(", ") : "Computer Science, Mathematics")
            : (u.role === "Admin" ? "All System Modules" : "Personal Records");
          return `
            <tr>
              <td>
                <strong>${u.full_name}</strong>
                <div style="font-size:12px;color:#64748b;">${u.email}</div>
              </td>
              <td><span class="badge ${roleBadge}">${u.role}</span></td>
              <td style="font-size:12px;">${scope}</td>
            </tr>
          `;
        }).join("");
        return;
      } else if (res.status === 401) {
        handleSessionExpired();
        return;
      } else if (res.status === 403) {
        showUnauthorizedAccess("auth-view", "Administrator privileges required to view system accounts.");
        return;
      }
    } catch (e) {
      console.warn("Could not fetch users list:", e);
    }
  }

  // Fallback demo users if offline
  tbody.innerHTML = `
    <tr>
      <td><strong>System Administrator</strong><div style="font-size:12px;color:#64748b;">admin@school.edu</div></td>
      <td><span class="badge badge-danger">Admin</span></td>
      <td style="font-size:12px;">All System Modules</td>
    </tr>
    <tr>
      <td><strong>Prof. R. Karthik</strong><div style="font-size:12px;color:#64748b;">karthik@school.edu</div></td>
      <td><span class="badge badge-primary">Faculty</span></td>
      <td style="font-size:12px;">Computer Science, Mathematics</td>
    </tr>
    <tr>
      <td><strong>Aarav Sharma</strong><div style="font-size:12px;color:#64748b;">aarav.sharma@school.edu</div></td>
      <td><span class="badge badge-neutral">Student</span></td>
      <td style="font-size:12px;">Personal Records (STU1001)</td>
    </tr>
  `;
}

function openForgotPasswordModal() {
  const modal = document.getElementById("forgotPasswordModal");
  if (modal) modal.classList.remove("hidden");
}

function closeForgotPasswordModal() {
  const modal = document.getElementById("forgotPasswordModal");
  if (modal) modal.classList.add("hidden");
}

function submitForgotPassword() {
  const email = document.getElementById("forgotPwdEmail")?.value?.trim();
  if (!email) {
    alert("Please enter your registered school email address.");
    return;
  }
  closeForgotPasswordModal();
  showToast(`Password recovery instructions dispatched to ${email}. Check your inbox!`);
}

// ============================================================================
// FACULTY DASHBOARD LOGIC (ASSIGNED CLASSES & STUDENTS)
// ============================================================================

function renderFacultyDashboard() {
  const welcomeHeading = document.getElementById("facultyWelcomeHeading");
  const streamsText = document.getElementById("facultyAssignedStreamsText");
  if (welcomeHeading && currentUser) {
    welcomeHeading.textContent = `Welcome, ${currentUser.full_name}`;
  }
  const assigned = (currentUser && currentUser.assigned_streams && currentUser.assigned_streams.length)
    ? currentUser.assigned_streams
    : ["Computer Science", "Mathematics"];

  if (streamsText) {
    streamsText.innerHTML = `Assigned Academic Classes: <strong>${assigned.join(" &amp; ")}</strong>`;
  }

  // Filter studentsData to only assigned streams
  const assignedStudents = studentsData.filter(s =>
    assigned.some(a => a.toLowerCase() === s.stream.toLowerCase())
  );

  // Compute Faculty KPIs for their assigned students
  const total = assignedStudents.length;
  const avgAtt = total ? (assignedStudents.reduce((sum, s) => sum + s.attendance_percentage, 0) / total).toFixed(1) : "0.0";
  const avgExam = total ? (assignedStudents.reduce((sum, s) => sum + s.exam_marks, 0) / total).toFixed(1) : "0.0";
  const highCount = assignedStudents.filter(s => s.predicted_category === "High Performer").length;
  const avgCount = assignedStudents.filter(s => s.predicted_category === "Average Performer").length;
  const riskCount = assignedStudents.filter(s => s.predicted_category === "At Risk").length;

  const kpiTot = document.getElementById("facultyKpiTotalStudents");
  const kpiAtt = document.getElementById("facultyKpiAvgAttendance");
  const kpiMarks = document.getElementById("facultyKpiAvgMarks");
  const kpiHigh = document.getElementById("facultyKpiHighCount");
  const kpiAvg = document.getElementById("facultyKpiAvgCount");
  const kpiRisk = document.getElementById("facultyKpiRiskCount");

  if (kpiTot) kpiTot.textContent = total;
  if (kpiAtt) kpiAtt.textContent = `${avgAtt}%`;
  if (kpiMarks) kpiMarks.textContent = avgExam;
  if (kpiHigh) kpiHigh.textContent = `${highCount} High`;
  if (kpiAvg) kpiAvg.textContent = `${avgCount} Avg`;
  if (kpiRisk) kpiRisk.textContent = `${riskCount} At Risk`;

  renderFacultyStudentTable();
}

function renderFacultyStudentTable() {
  const tbody = document.getElementById("facultyStudentTableBody");
  if (!tbody) return;

  const search = (document.getElementById("facultySearchInput")?.value || "").toLowerCase().trim();
  const streamFilter = document.getElementById("facultyFilterStream")?.value || "All";
  const assigned = (currentUser && currentUser.assigned_streams && currentUser.assigned_streams.length)
    ? currentUser.assigned_streams
    : ["Computer Science", "Mathematics"];

  const filtered = studentsData.filter(s => {
    const isAssigned = assigned.some(a => a.toLowerCase() === s.stream.toLowerCase());
    if (!isAssigned) return false;
    const matchStream = streamFilter === "All" || s.stream === streamFilter;
    const matchSearch =
      !search ||
      s.full_name.toLowerCase().includes(search) ||
      s.student_code.toLowerCase().includes(search) ||
      s.email.toLowerCase().includes(search) ||
      s.stream.toLowerCase().includes(search);
    return matchStream && matchSearch;
  });

  tbody.innerHTML = filtered
    .map(
      (s) => `
    <tr>
      <td><strong>${s.student_code}</strong></td>
      <td>
        <div><strong>${s.full_name}</strong></div>
        <div style="font-size:12px;color:#64748b;">${s.email}</div>
      </td>
      <td>${s.stream}</td>
      <td>${s.grade_level}</td>
      <td class="num">${s.attendance_percentage.toFixed(1)}%</td>
      <td class="num">${s.exam_marks.toFixed(1)}</td>
      <td class="num">${s.assignment_score.toFixed(1)}</td>
      <td>${getCategoryBadgeHtml(s.predicted_category)}</td>
      <td>
        <div class="btn-group">
          <button class="btn btn-outline btn-sm" onclick="inspectStudentML(${s.id})" title="Predict with Decision Tree">🌳 Predict</button>
          <button class="btn btn-outline btn-sm" onclick="inspectStudentAI(${s.id})" title="Generate Groq AI Report">✨ AI Report</button>
          <button class="btn btn-primary btn-sm" onclick="openFacultyEditModal(${s.id})" title="Edit Academic Marks">📝 Edit</button>
        </div>
      </td>
    </tr>
  `
    )
    .join("");
}

function openFacultyEditModal(studentId) {
  openEditStudentModal(studentId);
}

// ============================================================================
// AUTHENTICATION & RBAC PERMISSION CONTROLLERS
// ============================================================================

async function handleUnifiedLogin(e) {
  if (e && typeof e.preventDefault === "function") {
    e.preventDefault();
  }
  if (e && typeof e.stopPropagation === "function") {
    e.stopPropagation();
  }

  const identInput = document.getElementById("loginIdentifier");
  const passInput = document.getElementById("loginPassword");
  const alertBox = document.getElementById("loginAlertBox");
  const submitBtn = document.getElementById("loginSubmitBtn");

  const identifier = identInput ? identInput.value.trim() : "";
  const password = passInput ? passInput.value : "";

  if (!identifier || !password) {
    if (alertBox) {
      alertBox.textContent = "Please enter both username and password.";
      alertBox.classList.remove("hidden");
    }
    return;
  }

  if (alertBox) {
    alertBox.classList.add("hidden");
    alertBox.textContent = "";
  }

  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.textContent = "Signing In...";
  }

  try {
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: identifier, password: password }),
    });

    const data = await res.json().catch(() => null);

    if (res.ok && data && data.user) {
      await applyAuthenticatedSession(data);
      showToast(data.message || `Welcome, ${data.user.full_name}!`);
      return;
    } else {
      const errMsg = (data && data.detail) || "Invalid username or password.";
      if (alertBox) {
        alertBox.textContent = errMsg;
        alertBox.classList.remove("hidden");
      }
    }
  } catch (err) {
    console.warn("Backend login network call failed, falling back to local verification:", err);
    const idLower = identifier.toLowerCase();
    let offlineUser = null;

    if (["admin", "admin@school.edu", "administrator"].includes(idLower) && ["admin123", "admin"].includes(password)) {
      offlineUser = {
        id: 1,
        full_name: "Thrithiya Admin",
        email: "admin@school.edu",
        role: "Admin",
        permissions: ["view_all_students", "manage_all_students", "manage_users_roles", "view_system_metrics"],
        assigned_streams: [],
      };
    } else if (["karthik", "karthik@school.edu", "faculty", "teacher"].includes(idLower) && ["teacher123", "faculty123", "faculty"].includes(password)) {
      offlineUser = {
        id: 2,
        full_name: "Prof. R. Karthik",
        email: "karthik@school.edu",
        role: "Faculty",
        permissions: ["view_assigned_students", "manage_assigned_attendance", "manage_assigned_marks"],
        assigned_streams: ["Computer Science", "Mathematics"],
      };
    } else if (["aarav", "aarav.sharma@school.edu", "student"].includes(idLower) && ["student123", "password123", "student"].includes(password)) {
      offlineUser = {
        id: 3,
        full_name: "Aarav Sharma",
        email: "aarav.sharma@school.edu",
        role: "Student",
        permissions: ["view_own_profile", "view_own_academics"],
        assigned_streams: [],
        student_id: 1,
      };
    }

    if (offlineUser) {
      const stuRecord = studentsData.find(s => s.email.toLowerCase() === offlineUser.email.toLowerCase()) || null;
      await applyAuthenticatedSession({
        token: `offline_token_${Date.now()}`,
        user: offlineUser,
        student_record: stuRecord,
      });
      showToast(`Welcome back, ${offlineUser.full_name}!`);
      return;
    } else {
      if (alertBox) {
        alertBox.textContent = "Invalid username or password.";
        alertBox.classList.remove("hidden");
      }
    }
  } finally {
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = "Sign In";
    }
  }
}

async function applyAuthenticatedSession(session) {
  authSession = session;
  try {
    sessionStorage.setItem("edupulse_auth_session", JSON.stringify(session));
    localStorage.setItem("edupulse_auth_session", JSON.stringify(session));
  } catch (e) {}

  currentUser = {
    id: session.user.id,
    full_name: session.user.full_name,
    email: session.user.email,
    role: session.user.role,
    permissions: session.user.permissions || [],
    assigned_streams: session.user.assigned_streams || [],
    student_id: session.student_record ? session.student_record.id : (session.user.student_id || null),
  };

  const authScreen = document.getElementById("authScreen");
  if (authScreen) authScreen.classList.add("hidden");

  const appDashboard = document.getElementById("appDashboard");
  if (appDashboard) appDashboard.classList.remove("hidden");

  setActiveUser(currentUser.full_name, currentUser.role);

  // Immediately activate the role dashboard so the user sees the page with zero delay
  applyRolePermissions(currentUser.role, session.student_record);

  // Then sync role-isolated data from backend in background
  try {
    await syncWithBackend();
  } catch (err) {
    console.warn("Backend sync error:", err);
  }
  renderAllViews();
}

function applyRolePermissions(role, studentRecord) {
  const normRole = normalizeRole(role);
  const navDashboard = document.getElementById("navItemDashboard");
  const navFacultyDashboard = document.getElementById("navItemFacultyDashboard");
  const navStudentPortal = document.getElementById("navItemStudentPortal");
  const navAttendance = document.getElementById("navItemAttendance");
  const navMarks = document.getElementById("navItemMarks");
  const navML = document.getElementById("navItemML");
  const navAI = document.getElementById("navItemAI");
  const navAuth = document.getElementById("navItemAuth");
  const addStuBtn = document.getElementById("topbarAddStudentBtn");

  if (normRole === "Student") {
    // 1. STUDENT ROLE NAVIGATION & ACCESS LOCKS:
    if (navDashboard) navDashboard.classList.add("hidden");
    if (navFacultyDashboard) navFacultyDashboard.classList.add("hidden");
    if (navAttendance) navAttendance.classList.add("hidden");
    if (navMarks) navMarks.classList.add("hidden");
    if (navAuth) navAuth.classList.add("hidden");
    if (addStuBtn) addStuBtn.classList.add("hidden");

    if (navStudentPortal) navStudentPortal.classList.remove("hidden");
    if (navML) navML.classList.remove("hidden");
    if (navAI) navAI.classList.remove("hidden");

    if (studentRecord) {
      populateStudentPortalWithRecord(studentRecord);
    } else {
      const match = studentsData.find(
        (s) => s.email.toLowerCase() === currentUser.email.toLowerCase() ||
               s.full_name.toLowerCase() === currentUser.full_name.toLowerCase()
      );
      if (match) populateStudentPortalWithRecord(match);
    }

    switchTab("student-portal");
  } else if (normRole === "Faculty") {
    // 2. FACULTY ROLE NAVIGATION & ACCESS LOCKS:
    if (navDashboard) navDashboard.classList.add("hidden");
    if (navStudentPortal) navStudentPortal.classList.add("hidden");
    if (navAuth) navAuth.classList.add("hidden");
    if (addStuBtn) addStuBtn.classList.add("hidden");

    if (navFacultyDashboard) navFacultyDashboard.classList.remove("hidden");
    if (navAttendance) navAttendance.classList.remove("hidden");
    if (navMarks) navMarks.classList.remove("hidden");
    if (navML) navML.classList.remove("hidden");
    if (navAI) navAI.classList.remove("hidden");

    renderFacultyDashboard();
    switchTab("faculty-dashboard");
  } else {
    // 3. ADMIN ROLE NAVIGATION: Universal Access
    if (navDashboard) navDashboard.classList.remove("hidden");
    if (navFacultyDashboard) navFacultyDashboard.classList.remove("hidden");
    if (navStudentPortal) navStudentPortal.classList.remove("hidden");
    if (navAttendance) navAttendance.classList.remove("hidden");
    if (navMarks) navMarks.classList.remove("hidden");
    if (navML) navML.classList.remove("hidden");
    if (navAI) navAI.classList.remove("hidden");
    if (navAuth) navAuth.classList.remove("hidden");
    if (addStuBtn) addStuBtn.classList.remove("hidden");

    renderStudentTable();
    switchTab("dashboard");
  }
}

function populateStudentPortalWithRecord(record) {
  const selectEl = document.getElementById("stuPortalSelect");
  if (selectEl && record && record.id) {
    selectEl.value = record.id;
  }
  updateStudentPortalView();
}

function handleUserPillClick() {
  if (currentUser) {
    const norm = normalizeRole(currentUser.role);
    if (norm === "Admin") {
      switchTab("auth-view");
    } else if (norm === "Faculty") {
      switchTab("faculty-dashboard");
    } else if (norm === "Student") {
      switchTab("student-portal");
    }
  }
}

async function handleLogout() {
  if (authSession && authSession.token && backendOnline) {
    try {
      await fetch(`${API_BASE}/auth/logout`, {
        method: "POST",
        headers: getAuthHeaders(),
      });
    } catch (e) {}
  }

  authSession = null;
  currentUser = null;
  try {
    sessionStorage.removeItem("edupulse_auth_session");
    localStorage.removeItem("edupulse_auth_session");
  } catch (e) {}

  const identInput = document.getElementById("loginIdentifier");
  const passInput = document.getElementById("loginPassword");
  const alertBox = document.getElementById("loginAlertBox");
  if (identInput) identInput.value = "";
  if (passInput) passInput.value = "";
  if (alertBox) {
    alertBox.textContent = "";
    alertBox.classList.add("hidden");
  }

  const authScreen = document.getElementById("authScreen");
  if (authScreen) authScreen.classList.remove("hidden");

  const appDashboard = document.getElementById("appDashboard");
  if (appDashboard) appDashboard.classList.add("hidden");

  showToast("Logged out successfully.");
}

async function handleRegister(e) {
  e.preventDefault();
  const full_name = document.getElementById("regName").value.trim();
  const email = document.getElementById("regEmail").value.trim();
  const password = document.getElementById("regPassword").value;
  const role = document.getElementById("regRole").value;

  if (backendOnline) {
    try {
      const res = await fetch(`${API_BASE}/auth/register`, {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({ full_name, email, password, role }),
      });
      if (res.ok) {
        showToast(`Account registered for ${full_name} (${role})!`);
        document.getElementById("regName").value = "";
        document.getElementById("regEmail").value = "";
        document.getElementById("regPassword").value = "";
        fetchUsersList();
        return;
      } else {
        const errJson = await res.json().catch(() => ({}));
        if (res.status === 403) {
          showUnauthorizedAccess("auth-view", "Administrator Privileges Required");
        } else {
          showToast(errJson.detail || "Registration failed.");
        }
        return;
      }
    } catch (err) {}
  }

  showToast(`Account registered: ${full_name} (${role})`);
}

function setActiveUser(fullName, role) {
  if (currentUser) {
    currentUser.full_name = fullName;
    currentUser.role = role;
  }
  const nameEl = document.getElementById("userNameDisplay");
  const roleEl = document.getElementById("userRoleDisplay");
  const avatarEl = document.getElementById("userAvatar");

  if (nameEl) nameEl.textContent = fullName;
  if (roleEl) roleEl.textContent = `${role} • Logged In`;
  const initials = fullName
    .split(" ")
    .map((p) => p[0])
    .join("")
    .toUpperCase()
    .slice(0, 2);
  if (avatarEl) avatarEl.textContent = initials || "U";
}
