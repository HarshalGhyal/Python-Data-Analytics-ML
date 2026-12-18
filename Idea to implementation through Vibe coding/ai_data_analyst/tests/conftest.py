"""
conftest.py
===========
TASK: Make the project importable from the tests folder.

Why this file exists:
- pytest adds the test file's own folder to sys.path, not the project root.
- The application code lives in `src/`, so a test needs the project root on
  sys.path before `from src...` works.
- Doing it here keeps every test file free of path boilerplate.
"""

import sys
from pathlib import Path

# TASK 1: Locate the project root (the folder that contains `src/`).
# __file__ is .../ai_data_analyst/tests/conftest.py, so parents[1] is the root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# TASK 2: Insert it once, at the front, so `import src` resolves locally.
# The membership check prevents duplicate entries when pytest imports this
# file more than once (for example with --import-mode=importlib).
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
