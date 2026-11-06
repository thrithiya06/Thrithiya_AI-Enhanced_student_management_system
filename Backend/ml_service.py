"""
Machine Learning Service for FastAPI Backend
Loads the trained Decision Tree model (student_model.pkl) and label encoder (label_encoder.pkl)
from the ML/ directory and performs real-time Student Performance Prediction.
Author: Thrithiya
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "ML"))

# Add ML_DIR to sys.path so pickle can unserialize NativeDecisionTreeClassifier if needed
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

import train_model  # noqa: E402
from train_model import NativeDecisionTreeClassifier, NativeLabelEncoder, _TreeNode  # noqa: E402, F401

# Register classes in __main__ namespace as well so pickle files saved when running
# `python train_model.py` as __main__ always unpickle cleanly inside uvicorn/FastAPI
import __main__
setattr(__main__, "NativeDecisionTreeClassifier", NativeDecisionTreeClassifier)
setattr(__main__, "NativeLabelEncoder", NativeLabelEncoder)
setattr(__main__, "_TreeNode", _TreeNode)

MODEL_PATH = os.path.join(ML_DIR, "student_model.pkl")
ENCODER_PATH = os.path.join(ML_DIR, "label_encoder.pkl")
METRICS_PATH = os.path.join(ML_DIR, "model_metrics.json")

FEATURE_COLUMNS = [
    "attendance_percentage",
    "exam_marks",
    "assignment_score",
    "study_hours_per_week",
    "previous_gpa",
]


class StudentMLPredictor:
    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.metrics = {}
        self.load_or_train()

    def load_or_train(self):
        """Loads trained Decision Tree model from ML/student_model.pkl or trains it if missing."""
        if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
            print("[ML Service] Model artifacts not found. Running train_decision_tree()...")
            self.model, self.label_encoder, self.metrics = train_model.train_decision_tree()
            return

        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            self.label_encoder = pickle.load(f)

        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "r") as f:
                self.metrics = json.load(f)

        print(f"[ML Service] Loaded Decision Tree model from {MODEL_PATH}")

    def predict_student_performance(
        self,
        attendance_percentage: float,
        exam_marks: float,
        assignment_score: float,
        study_hours_per_week: float = 12.0,
        previous_gpa: float = 3.0,
    ) -> dict:
        """
        Runs the trained Decision Tree model on student input features and returns:
        - predicted_category ('High Performer', 'Average Performer', or 'At Risk')
        - confidence_percentage
        - class_probabilities
        - feature_importances
        """
        input_dict = {
            "attendance_percentage": float(attendance_percentage),
            "exam_marks": float(exam_marks),
            "assignment_score": float(assignment_score),
            "study_hours_per_week": float(study_hours_per_week),
            "previous_gpa": float(previous_gpa),
        }
        X_df = pd.DataFrame([input_dict])[FEATURE_COLUMNS]

        pred_idx = self.model.predict(X_df)[0]
        predicted_label = str(self.label_encoder.inverse_transform([pred_idx])[0])

        probs = self.model.predict_proba(X_df)[0]
        classes = [str(c) for c in self.label_encoder.classes_]
        class_probabilities = {
            cls_name: round(float(prob) * 100.0, 2)
            for cls_name, prob in zip(classes, probs)
        }
        confidence_pct = round(float(np.max(probs)) * 100.0, 2)

        feature_importances = {
            col: round(float(imp) * 100.0, 2)
            for col, imp in zip(FEATURE_COLUMNS, self.model.feature_importances_)
        }

        return {
            "predicted_category": predicted_label,
            "confidence_percentage": confidence_pct,
            "class_probabilities": class_probabilities,
            "feature_importances": feature_importances,
            "input_features": input_dict,
            "algorithm": "Decision Tree Classifier (CART Gini)",
        }

    def get_model_metrics(self) -> dict:
        return self.metrics


ml_predictor = StudentMLPredictor()
