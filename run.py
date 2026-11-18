"""
Root Entry-Point for AI-Enhanced Student Management System
Allows starting the application directly from the root directory using:
    uvicorn run:app --reload --port 8000
    or
    python run.py
"""

import os
import sys
import importlib.util

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, "Backend")

# Ensure Backend directory is on python search path for relative imports (database, models, ml_service)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Dynamically load FastAPI application from Backend/main.py
backend_main_path = os.path.join(BACKEND_DIR, "main.py")
spec = importlib.util.spec_from_file_location("backend_main_module", backend_main_path)
backend_main_module = importlib.util.module_from_spec(spec)
sys.modules["backend_main_module"] = backend_main_module
spec.loader.exec_module(backend_main_module)

app = backend_main_module.app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("run:app", host="127.0.0.1", port=8000, reload=True)
