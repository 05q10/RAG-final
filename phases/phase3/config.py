# phase3/config.py

import os
from dotenv import load_dotenv

# =========================
# LOAD ENVIRONMENT
# =========================

load_dotenv()

# =========================
# API SETTINGS
# =========================

MAX_RETRIES = 3

# =========================
# TRAVERSAL SETTINGS
# =========================

TOP_K = 3

MAX_DEPTH = 10

CONFIDENCE_THRESHOLD = 0.7
