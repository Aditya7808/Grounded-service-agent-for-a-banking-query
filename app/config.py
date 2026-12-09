"""Configuration, constants, and prompt versioning for the banking service agent."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
POLICY_CORPUS_DIR = DATA_DIR / "policy_corpus"
ACCOUNTS_FILE = DATA_DIR / "accounts.json"
EVAL_SEED_FILE = DATA_DIR / "eval_seed.csv"
TRACES_FILE = BASE_DIR / "traces.jsonl"

PROMPT_VERSION = "v1.0.0"

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

# Approximate USD per 1M tokens for cost accounting
MODEL_PRICING_PER_1M = {
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.8-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-pro": {"input": 1.25, "output": 5.00},
}

# Reference date aligned with synthetic accounts.json (due_date 2026-09-08, last_limit_increase 2026-06-19)
REFERENCE_DATE_ISO = os.getenv("REFERENCE_DATE_ISO", "2026-09-01")

# Valid service request queues and SLAs from POL-SVC-006
SERVICE_REQUEST_QUEUES: dict[str, int] = {
    "CARDS_URGENT": 4,
    "DISPUTES": 48,      # 2 working days
    "SELFSERVE": 24,     # 1 working day
    "CREDIT_OPS": 72,    # 3 working days
    "PAYMENTS": 48,      # 2 working days
    "COMPLAINTS": 120,   # 5 working days
    "GENERAL": 24,       # 1 working day
}

# Policy governance rules
NON_POLICY_DOC_IDS = {"POL-OPS-012"}
SUPERSEDED_DOCS = {
    "POL-CRD-011": "POL-CRD-001",  # POL-CRD-001 s.3 (6 months) prevails over POL-CRD-011 (3 months)
}

APPROVED_ADVERSE_ACTION_CODES = {
    "AA01": "recent missed payments",
    "AA02": "existing obligations relative to income",
    "AA03": "limited credit history with us",
    "AA04": "an open dispute on the account",
    "AA05": "a recent change to your limit",
    "AA06": "information we hold needs to be refreshed",
}
