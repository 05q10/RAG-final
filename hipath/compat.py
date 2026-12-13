import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASES_DIR = os.path.join(PROJECT_ROOT, "phases")

for p in (PROJECT_ROOT, PHASES_DIR):
    if p not in sys.path:
        sys.path.append(p)