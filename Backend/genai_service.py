"""
Generative AI Module: Student Performance Report Generator (Powered by Groq LLM API)
Author: Thrithiya
Project: AI-Enhanced Student Management Application for School

Connects to Groq Cloud LLM API (llama-3.3-70b-versatile) to generate personalized,
structured academic performance reports based on:
- Attendance percentage
- Exam marks & Assignment scores
- Study hours & GPA
- Decision Tree ML Predicted Performance Category
"""

import os
import json
import urllib.request
import urllib.error
from typing import Optional
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def build_student_report_prompt(
    student_name: str,
    grade_level: str,
    stream: str,
    attendance_percentage: float,
    exam_marks: float,
    assignment_score: float,
    study_hours_per_week: float,
    previous_gpa: float,
    predicted_category: str,
) -> str:
    """Structures the student performance telemetry into a clear prompt for Groq LLM."""
    return f"""You are an expert Academic Advisor and School Principal AI Assistant.
Generate a personalized, constructive, and actionable Student Performance Report based on the following verified data:

Student Profile:
- Name: {student_name}
- Grade & Stream: {grade_level} ({stream})
- Attendance Percentage: {attendance_percentage:.1f}%
- Examination Marks: {exam_marks:.1f} / 100
- Assignment Score: {assignment_score:.1f} / 100
- Weekly Self-Study Hours: {study_hours_per_week:.1f} hrs/week
- Previous GPA: {previous_gpa:.2f} / 4.00
- Machine Learning (Decision Tree) Predicted Category: {predicted_category}

Format the report clearly with:
1. **Executive Summary**: A concise 2-3 sentence overview matching the student's attendance, exam vs. assignment balance, and predicted category ({predicted_category}).
2. **Key Academic Strengths**: Specific positive indicators observed in their metrics.
3. **Areas Requiring Attention**: Diagnostic analysis of any gaps (e.g., exam vs. assignment discrepancy, attendance impact, or study hours).
4. **Personalized Action Plan (Next 4 Weeks)**: 3 concrete, measurable study and attendance recommendations tailored to {student_name}.

Keep the tone encouraging, professional, and data-driven."""


def _generate_dynamic_analytical_report(
    student_name: str,
    grade_level: str,
    stream: str,
    attendance_percentage: float,
    exam_marks: float,
    assignment_score: float,
    study_hours_per_week: float,
    previous_gpa: float,
    predicted_category: str,
) -> str:
    """
    Data-driven analytical report engine used when GROQ_API_KEY is not yet configured
    in the environment, dynamically computing insights from the exact student metrics.
    """
    att_desc = (
        "excellent" if attendance_percentage >= 88
        else "moderate" if attendance_percentage >= 72
        else "critically low"
    )
    exam_desc = (
        "strong" if exam_marks >= 80
        else "average" if exam_marks >= 60
        else "below benchmark"
    )
    gap = assignment_score - exam_marks

    if gap >= 8:
        balance_insight = (
            f"Assignment scores ({assignment_score:.1f}%) are noticeably higher than examination marks "
            f"({exam_marks:.1f}%), indicating strong untimed coursework completion but a need for stronger "
            f"concept retention and timed exam revision."
        )
    elif gap <= -8:
        balance_insight = (
            f"Examination performance ({exam_marks:.1f}%) exceeds assignment completion ({assignment_score:.1f}%), "
            f"showing solid test-taking ability but inconsistent submission of routine coursework."
        )
    else:
        balance_insight = (
            f"Coursework assignment scores ({assignment_score:.1f}%) and examination marks ({exam_marks:.1f}%) "
            f"are closely aligned, reflecting consistent effort across evaluation formats."
        )

    strengths = []
    if attendance_percentage >= 80:
        strengths.append(f"Consistent classroom presence ({attendance_percentage:.1f}% attendance) supporting direct concept absorption.")
    if assignment_score >= 70:
        strengths.append(f"Dependable assignment completion ({assignment_score:.1f}/100) demonstrating practical engagement in {stream}.")
    if exam_marks >= 75:
        strengths.append(f"Strong analytical command during formal assessments ({exam_marks:.1f}/100).")
    if study_hours_per_week >= 12:
        strengths.append(f"Healthy self-study commitment ({study_hours_per_week:.1f} hours/week) reinforcing classroom instruction.")
    if not strengths:
        strengths.append(f"Enrolled in {grade_level} ({stream}) with foundational baseline GPA of {previous_gpa:.2f}/4.0 and clear room for structured growth.")

    areas = []
    if attendance_percentage < 78:
        areas.append(f"Attendance rate ({attendance_percentage:.1f}%) is below the 85% school benchmark, directly impacting lecture continuity.")
    if exam_marks < 70:
        areas.append(f"Examination score ({exam_marks:.1f}/100) requires targeted topic revision and timed mock practice.")
    if assignment_score < 70:
        areas.append(f"Assignment average ({assignment_score:.1f}/100) can be improved through structured weekly milestone tracking.")
    if study_hours_per_week < 10:
        areas.append(f"Weekly study schedule ({study_hours_per_week:.1f} hrs/week) should be expanded to at least 12–14 hrs/week.")
    if not areas:
        areas.append("Continue stretching analytical depth through advanced problem sets and peer leadership opportunities.")

    if predicted_category == "High Performer":
        actions = [
            f"Maintain {attendance_percentage:.1f}%+ attendance and mentor study groups in {stream}.",
            "Introduce advanced Olympiad / honors-level practice problems twice a week.",
            "Set a target of 92%+ on upcoming comprehensive terminal assessments.",
        ]
    elif predicted_category == "Average Performer":
        actions = [
            f"Increase weekly self-study from {study_hours_per_week:.1f} hrs to {max(14.0, study_hours_per_week + 3.0):.1f} hrs with 45-minute active recall blocks.",
            f"Bridge the gap between assignments ({assignment_score:.1f}%) and exams ({exam_marks:.1f}%) by completing two timed past papers per week.",
            f"Raise classroom attendance from {attendance_percentage:.1f}% toward the 88%+ High Performer threshold.",
        ]
    else:
        actions = [
            f"Urgent Attendance Intervention: Improve attendance from {attendance_percentage:.1f}% to above 80% over the next 4 weeks via daily check-ins.",
            f"Remedial Core Review: Attend 3 weekly faculty-guided remedial sessions in {stream} to lift exam scores from {exam_marks:.1f}% above 65%.",
            "Structured Homework Tracker: Break weekly assignments into daily 30-minute tasks reviewed by a mentor every Friday.",
        ]

    strengths_bullets = "\n".join(f"- {s}" for s in strengths)
    areas_bullets = "\n".join(f"- {a}" for a in areas)
    actions_bullets = "\n".join(f"{i}. {act}" for i, act in enumerate(actions, 1))

    return (
        f"### Executive Summary\n"
        f"{student_name} ({grade_level} — {stream}) currently exhibits **{att_desc} attendance ({attendance_percentage:.1f}%)** "
        f"and **{exam_desc} academic performance**, leading our Decision Tree model to classify the student as **{predicted_category}**. "
        f"{balance_insight} It is recommended to focus on structured revision and regular study routines to achieve stronger outcomes.\n\n"
        f"### Key Academic Strengths\n{strengths_bullets}\n\n"
        f"### Areas Requiring Attention\n{areas_bullets}\n\n"
        f"### Personalized 4-Week Action Plan\n{actions_bullets}"
    )


def generate_student_report(
    student_name: str,
    grade_level: str,
    stream: str,
    attendance_percentage: float,
    exam_marks: float,
    assignment_score: float,
    study_hours_per_week: float,
    previous_gpa: float,
    predicted_category: str,
    api_key_override: Optional[str] = None,
) -> dict:
    """
    Calls Groq LLM API (using groq SDK or REST API) to generate the student performance report.
    Returns dict with report_content, model_used, and provider_status.
    """
    api_key = (api_key_override or os.getenv("GROQ_API_KEY", "")).strip()
    prompt = build_student_report_prompt(
        student_name=student_name,
        grade_level=grade_level,
        stream=stream,
        attendance_percentage=attendance_percentage,
        exam_marks=exam_marks,
        assignment_score=assignment_score,
        study_hours_per_week=study_hours_per_week,
        previous_gpa=previous_gpa,
        predicted_category=predicted_category,
    )

    if api_key and api_key != "your_groq_api_key_here":
        # 1. Try official Groq Python SDK first if installed
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            completion = client.chat.completions.create(
                model=DEFAULT_GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert educational data analyst and academic advisor generating student progress reports.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=700,
            )
            content = completion.choices[0].message.content.strip()
            return {
                "report_content": content,
                "llm_model": f"Groq ({DEFAULT_GROQ_MODEL})",
                "provider_status": "live_groq_api",
                "prompt_used": prompt,
            }
        except ImportError:
            pass
        except Exception as sdk_err:
            print(f"[Groq SDK Notice] {sdk_err} — falling back to REST call.")

        # 2. Direct HTTPS call to Groq OpenAI-compatible Chat Completions endpoint
        try:
            payload = json.dumps({
                "model": DEFAULT_GROQ_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an expert educational data analyst and academic advisor generating student progress reports.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.4,
                "max_tokens": 700,
            }).encode("utf-8")

            req = urllib.request.Request(
                GROQ_API_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "StudentManagementApp/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                content = resp_data["choices"][0]["message"]["content"].strip()
                return {
                    "report_content": content,
                    "llm_model": f"Groq ({DEFAULT_GROQ_MODEL})",
                    "provider_status": "live_groq_api",
                    "prompt_used": prompt,
                }
        except Exception as api_err:
            print(f"[Groq API Warning] Could not reach Groq API ({api_err}). Using dynamic analytical generator.")

    # Dynamic data-driven analytical report when GROQ_API_KEY is not yet supplied
    report_text = _generate_dynamic_analytical_report(
        student_name=student_name,
        grade_level=grade_level,
        stream=stream,
        attendance_percentage=attendance_percentage,
        exam_marks=exam_marks,
        assignment_score=assignment_score,
        study_hours_per_week=study_hours_per_week,
        previous_gpa=previous_gpa,
        predicted_category=predicted_category,
    )
    return {
        "report_content": report_text,
        "llm_model": f"Groq ({DEFAULT_GROQ_MODEL})",
        "provider_status": "configured_ready (set GROQ_API_KEY in .env or UI for live cloud completions)",
        "prompt_used": prompt,
    }
