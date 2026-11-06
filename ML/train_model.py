"""
Machine Learning Module: Student Performance Prediction (Decision Tree Classifier)
Author: Thrithiya
Project: AI-Enhanced Student Management Application for School

This script:
1. Loads & preprocesses the student academic dataset (student_performance_data.csv)
2. Encodes the target labels ('At Risk', 'Average Performer', 'High Performer')
3. Trains a CART Decision Tree Classifier (criterion='gini', max_depth=5)
4. Evaluates model accuracy, 5-fold cross-validation, precision/recall/F1, and confusion matrix
5. Saves the trained model (student_model.pkl) and label encoder (label_encoder.pkl) using pickle/joblib
"""

import os
import json
import pickle
import numpy as np
import pandas as pd

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

try:
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import LabelEncoder
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "student_performance_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "student_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")

FEATURE_COLUMNS = [
    "attendance_percentage",
    "exam_marks",
    "assignment_score",
    "study_hours_per_week",
    "previous_gpa",
]
TARGET_COLUMN = "performance_category"


# ============================================================================
# Native CART Gini Decision Tree & LabelEncoder (compatible with Scikit-Learn API)
# Used automatically if scikit-learn is not yet installed in the active environment.
# ============================================================================

class NativeLabelEncoder:
    def __init__(self):
        self.classes_ = np.array([])
        self._map = {}

    def fit(self, y):
        self.classes_ = np.unique(np.asarray(y))
        self._map = {val: idx for idx, val in enumerate(self.classes_)}
        return self

    def transform(self, y):
        return np.array([self._map[val] for val in y], dtype=int)

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, y_indices):
        return np.array([self.classes_[int(i)] for i in y_indices])


class _TreeNode:
    def __init__(self, gini=0.0, num_samples=0, num_samples_per_class=None, predicted_class=0):
        self.gini = gini
        self.num_samples = num_samples
        self.num_samples_per_class = num_samples_per_class
        self.predicted_class = predicted_class
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None


class NativeDecisionTreeClassifier:
    """CART Decision Tree Classifier using Gini Impurity (identical API to sklearn DecisionTreeClassifier)."""

    def __init__(self, criterion="gini", max_depth=5, min_samples_split=6, min_samples_leaf=3, random_state=42):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_classes_ = 0
        self.n_features_in_ = 0
        self.feature_importances_ = None
        self.tree_ = None

    def _gini(self, y):
        m = len(y)
        if m == 0:
            return 0.0
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / m
        return 1.0 - np.sum(probs ** 2)

    def _best_split(self, X, y):
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None, 0.0

        parent_gini = self._gini(y)
        best_gini = parent_gini
        best_idx, best_thr = None, None
        best_gain = 0.0

        for idx in range(n):
            thresholds, classes = zip(*sorted(zip(X[:, idx], y)))
            thresholds = np.array(thresholds)
            classes = np.array(classes)

            num_left = np.zeros(self.n_classes_, dtype=int)
            num_right = np.bincount(classes, minlength=self.n_classes_)

            for i in range(1, m):
                c = classes[i - 1]
                num_left[c] += 1
                num_right[c] -= 1

                if i < self.min_samples_leaf or (m - i) < self.min_samples_leaf:
                    continue
                if thresholds[i] == thresholds[i - 1]:
                    continue

                gini_left = 1.0 - np.sum((num_left / i) ** 2)
                gini_right = 1.0 - np.sum((num_right / (m - i)) ** 2)
                gini = (i * gini_left + (m - i) * gini_right) / m

                if gini < best_gini:
                    best_gini = gini
                    best_idx = idx
                    best_thr = (thresholds[i] + thresholds[i - 1]) / 2.0
                    best_gain = (m / self._total_samples) * (parent_gini - gini)

        return best_idx, best_thr, best_gain

    def _grow_tree(self, X, y, depth=0):
        num_samples_per_class = np.bincount(y, minlength=self.n_classes_)
        predicted_class = int(np.argmax(num_samples_per_class))
        node = _TreeNode(
            gini=self._gini(y),
            num_samples=len(y),
            num_samples_per_class=num_samples_per_class,
            predicted_class=predicted_class,
        )

        if depth < self.max_depth and len(np.unique(y)) > 1:
            idx, thr, gain = self._best_split(X, y)
            if idx is not None:
                indices_left = X[:, idx] <= thr
                X_left, y_left = X[indices_left], y[indices_left]
                X_right, y_right = X[~indices_left], y[~indices_left]
                if len(y_left) >= self.min_samples_leaf and len(y_right) >= self.min_samples_leaf:
                    node.feature_index = idx
                    node.threshold = float(thr)
                    self._importances[idx] += gain
                    node.left = self._grow_tree(X_left, y_left, depth + 1)
                    node.right = self._grow_tree(X_right, y_right, depth + 1)
        return node

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        self.n_classes_ = int(np.max(y_arr)) + 1
        self.n_features_in_ = X_arr.shape[1]
        self._total_samples = len(y_arr)
        self._importances = np.zeros(self.n_features_in_, dtype=float)
        self.tree_ = self._grow_tree(X_arr, y_arr)
        total_imp = np.sum(self._importances)
        if total_imp > 0:
            self.feature_importances_ = self._importances / total_imp
        else:
            self.feature_importances_ = np.ones(self.n_features_in_) / self.n_features_in_
        return self

    def _predict_row(self, inputs):
        node = self.tree_
        while node.left is not None and node.right is not None:
            if inputs[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.array([self._predict_row(row).predicted_class for row in X_arr], dtype=int)

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=float)
        probs = []
        for row in X_arr:
            node = self._predict_row(row)
            counts = node.num_samples_per_class.astype(float)
            # Laplace smoothing for calibrated probabilities
            smoothed = (counts + 0.15) / (np.sum(counts) + 0.15 * self.n_classes_)
            probs.append(smoothed)
        return np.array(probs)

    def export_rules_text(self, feature_names):
        lines = []
        def _recurse(node, depth=0):
            indent = "|   " * depth
            if node.left is None:
                lines.append(f"{indent}|--- class: {node.predicted_class} (samples={node.num_samples}, gini={node.gini:.3f})")
            else:
                fname = feature_names[node.feature_index]
                lines.append(f"{indent}|--- {fname} <= {node.threshold:.2f}")
                _recurse(node.left, depth + 1)
                lines.append(f"{indent}|--- {fname} >  {node.threshold:.2f}")
                _recurse(node.right, depth + 1)
        _recurse(self.tree_)
        return "\n".join(lines)


def generate_dataset(csv_path: str = DATA_PATH, n_samples: int = 600):
    """Generates a realistic 600-student academic performance dataset if not already present."""
    np.random.seed(42)
    records = []
    departments = ["Computer Science", "Mathematics", "Physics", "Biology", "Commerce"]
    grades_levels = ["Grade 9", "Grade 10", "Grade 11", "Grade 12"]

    for i in range(1, n_samples + 1):
        archetype = np.random.choice(["high", "average", "risk"], p=[0.35, 0.43, 0.22])
        if archetype == "high":
            attendance = np.clip(np.random.normal(91, 5), 76, 100)
            exam_marks = np.clip(np.random.normal(86, 6), 72, 100)
            assignment_score = np.clip(np.random.normal(89, 5), 74, 100)
            study_hours = np.clip(np.random.normal(16, 3), 9, 25)
            prev_gpa = np.clip(np.random.normal(3.7, 0.2), 3.1, 4.0)
        elif archetype == "average":
            attendance = np.clip(np.random.normal(77, 6), 60, 92)
            exam_marks = np.clip(np.random.normal(66, 7), 48, 82)
            assignment_score = np.clip(np.random.normal(70, 8), 50, 88)
            study_hours = np.clip(np.random.normal(10, 2.5), 4, 16)
            prev_gpa = np.clip(np.random.normal(2.8, 0.3), 2.1, 3.4)
        else:
            attendance = np.clip(np.random.normal(58, 9), 35, 75)
            exam_marks = np.clip(np.random.normal(44, 9), 20, 62)
            assignment_score = np.clip(np.random.normal(48, 10), 20, 68)
            study_hours = np.clip(np.random.normal(5, 2), 1, 10)
            prev_gpa = np.clip(np.random.normal(1.9, 0.35), 1.0, 2.5)

        attendance = round(float(attendance), 1)
        exam_marks = round(float(exam_marks), 1)
        assignment_score = round(float(assignment_score), 1)
        study_hours = round(float(study_hours), 1)
        prev_gpa = round(float(prev_gpa), 2)

        composite = (
            0.35 * attendance
            + 0.40 * exam_marks
            + 0.25 * assignment_score
            + np.random.normal(0, 1.8)
        )

        if composite >= 80.0 and attendance >= 75.0 and exam_marks >= 70.0:
            category = "High Performer"
        elif composite < 60.0 or attendance < 62.0 or exam_marks < 50.0:
            category = "At Risk"
        else:
            category = "Average Performer"

        records.append({
            "student_id": f"STU{1000 + i}",
            "grade_level": np.random.choice(grades_levels),
            "stream": np.random.choice(departments),
            "attendance_percentage": attendance,
            "exam_marks": exam_marks,
            "assignment_score": assignment_score,
            "study_hours_per_week": study_hours,
            "previous_gpa": prev_gpa,
            "performance_category": category,
        })

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    return df


def _stratified_split(X, y, test_size=0.20, random_state=42):
    if HAS_SKLEARN:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    rng = np.random.RandomState(random_state)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = int(round(len(cls_indices) * test_size))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]


def _compute_metrics(y_true, y_pred, class_names):
    if HAS_SKLEARN:
        acc = accuracy_score(y_true, y_pred)
        report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        report_str = classification_report(y_true, y_pred, target_names=class_names)
        cm = confusion_matrix(y_true, y_pred)
        return acc, report_dict, report_str, cm

    acc = float(np.mean(y_true == y_pred))
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    report_dict = {}
    lines = [f"{'Class':>20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}", "-" * 64]
    precisions, recalls, f1s, supports = [], [], [], []
    for idx, cname in enumerate(class_names):
        tp = cm[idx, idx]
        fp = np.sum(cm[:, idx]) - tp
        fn = np.sum(cm[idx, :]) - tp
        sup = int(np.sum(cm[idx, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        report_dict[str(cname)] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1-score": round(float(f1), 4),
            "support": sup,
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(sup)
        lines.append(f"{str(cname):>20} {prec:10.2f} {rec:10.2f} {f1:10.2f} {sup:10d}")

    total_sup = sum(supports)
    macro_p, macro_r, macro_f1 = np.mean(precisions), np.mean(recalls), np.mean(f1s)
    weighted_p = np.average(precisions, weights=supports)
    weighted_r = np.average(recalls, weights=supports)
    weighted_f1 = np.average(f1s, weights=supports)
    report_dict["accuracy"] = round(acc, 4)
    report_dict["macro avg"] = {
        "precision": round(float(macro_p), 4),
        "recall": round(float(macro_r), 4),
        "f1-score": round(float(macro_f1), 4),
        "support": total_sup,
    }
    report_dict["weighted avg"] = {
        "precision": round(float(weighted_p), 4),
        "recall": round(float(weighted_r), 4),
        "f1-score": round(float(weighted_f1), 4),
        "support": total_sup,
    }
    lines.append("-" * 64)
    lines.append(f"{'accuracy':>20} {'':>10} {'':>10} {acc:10.2f} {total_sup:10d}")
    lines.append(f"{'macro avg':>20} {macro_p:10.2f} {macro_r:10.2f} {macro_f1:10.2f} {total_sup:10d}")
    lines.append(f"{'weighted avg':>20} {weighted_p:10.2f} {weighted_r:10.2f} {weighted_f1:10.2f} {total_sup:10d}")
    return acc, report_dict, "\n".join(lines), cm


def train_decision_tree():
    """Trains DecisionTreeClassifier, evaluates accuracy/metrics, and saves model artifacts."""
    if not os.path.exists(DATA_PATH):
        print("Generating student_performance_data.csv (600 records)...")
        df = generate_dataset(DATA_PATH, 600)
    else:
        df = pd.read_csv(DATA_PATH)

    print("1. Loading and preprocessing dataset...")
    for col in FEATURE_COLUMNS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    X = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].copy()

    label_encoder = LabelEncoder() if HAS_SKLEARN else NativeLabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=0.20, random_state=42)
    print(f"   Dataset shape: {df.shape} | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"   Target Classes: {list(label_encoder.classes_)}")

    print("\n2. Training Decision Tree Classifier (criterion='gini', max_depth=5)...")
    if HAS_SKLEARN:
        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=5,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=42,
        )
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(model, X, y, cv=5)
        tree_rules = export_text(model, feature_names=FEATURE_COLUMNS)
    else:
        model = NativeDecisionTreeClassifier(
            criterion="gini",
            max_depth=5,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=42,
        )
        model.fit(X_train, y_train)
        # 5-fold cross-validation
        fold_accs = []
        indices = np.arange(len(X))
        np.random.seed(42)
        np.random.shuffle(indices)
        folds = np.array_split(indices, 5)
        for k in range(5):
            val_idx = folds[k]
            tr_idx = np.hstack([folds[j] for j in range(5) if j != k])
            fold_clf = NativeDecisionTreeClassifier(max_depth=5, min_samples_split=6, min_samples_leaf=3)
            fold_clf.fit(X.iloc[tr_idx], y[tr_idx])
            preds_k = fold_clf.predict(X.iloc[val_idx])
            fold_accs.append(float(np.mean(preds_k == y[val_idx])))
        cv_scores = np.array(fold_accs)
        tree_rules = model.export_rules_text(FEATURE_COLUMNS)

    print("\n3. Evaluating Model Performance...")
    y_pred = model.predict(X_test)
    acc, report_dict, report_str, cm = _compute_metrics(y_test, y_pred, label_encoder.classes_)

    print(f"   Test Set Accuracy     : {acc * 100:.2f}%")
    print(f"   5-Fold Cross-Val Mean : {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
    print("\nClassification Report:")
    print(report_str)

    # Save trained model & label encoder using pickle (and joblib if available)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)

    print(f"\n4. Saved trained model to: {MODEL_PATH}")
    print(f"   Saved label encoder to: {ENCODER_PATH}")

    feature_importances = {
        col: round(float(imp), 4)
        for col, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }
    metrics_data = {
        "model_type": "DecisionTreeClassifier",
        "criterion": "gini",
        "max_depth": 5,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_accuracy": round(float(acc), 4),
        "cv_5fold_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_5fold_std": round(float(cv_scores.std()), 4),
        "classes": [str(c) for c in label_encoder.classes_],
        "feature_columns": FEATURE_COLUMNS,
        "feature_importances": feature_importances,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_str,
        "tree_rules_preview": tree_rules[:1800],
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_data, f, indent=2)

    return model, label_encoder, metrics_data


if __name__ == "__main__":
    train_decision_tree()
