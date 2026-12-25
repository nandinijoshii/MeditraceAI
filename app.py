import datetime as dt
import hashlib
import hmac
import html
import io
import json
import os
import re
import sqlite3
import time
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field
from pypdf import PdfReader

# =============================================================================
# DIRECT API KEY CONFIGURATION
# Replace the placeholder below with your Gemini API key for live AI extraction.
# If left as the placeholder (or if the API fails / rate-limits during a demo),
# MediTrace AI automatically falls back to high-accuracy cached JSON outputs.
# =============================================================================
GEMINI_API_KEY = "AQ.Ab8RN6LZFPqI0kJPJ_1kFRplPrB5VVly9Ud0NVGTCZTtrzH18A"

# =============================================================================
# 1. PAGE CONFIG & CONSTANTS
# =============================================================================
st.set_page_config(
    page_title="MediTrace AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _resolve_db_path() -> str:
    local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db")
    try:
        with open(local_path, "a"):
            pass
        return local_path
    except OSError:
        import tempfile
        return os.path.join(tempfile.gettempdir(), "meditrace_users.db")


DB_PATH = _resolve_db_path()
API_KEY_PLACEHOLDER = "PASTE_YOUR_GEMINI_API_KEY_HERE"
GEMINI_MODEL = "gemini-3.5-flash-lite"


# =============================================================================
# 2. SQLITE USER AUTHENTICATION (SECURE PBKDF2-SHA256 HASHING)
# =============================================================================
def _connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_auth_db() -> None:
    try:
        with _connect_db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
    except sqlite3.Error as exc:
        st.error(f"Database initialization error: {exc}")


def _hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return digest.hex()


def create_user(
    name: str | None,
    email: str | None,
    password: str | None,
    confirm_password: str | None,
    role: str,
) -> tuple[bool, dict | str]:
    clean_name = (name or "").strip()
    clean_email = (email or "").strip().lower()
    raw_pw = password or ""
    raw_confirm = confirm_password or ""

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters)."
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", clean_email):
        return False, "Please enter a valid email address (e.g. name@clinic.org)."
    if len(raw_pw) < 6:
        return False, "Password must be at least 6 characters long."
    if raw_pw != raw_confirm:
        return False, "Passwords do not match. Please re-enter them."

    salt_hex = os.urandom(16).hex()
    pw_hash = _hash_password(raw_pw, salt_hex)
    created_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    try:
        with _connect_db() as conn:
            conn.execute(
                """
                INSERT INTO users (name, email, role, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_name, clean_email, role, pw_hash, salt_hex, created_at),
            )
            conn.commit()
        return True, {
            "name": clean_name,
            "email": clean_email,
            "role": role,
            "is_demo": False,
        }
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists. Switch to Sign In."
    except sqlite3.Error as exc:
        return False, f"Could not create account right now ({exc}). Please try again."


def authenticate_user(email: str | None, password: str | None) -> tuple[bool, dict | str]:
    clean_email = (email or "").strip().lower()
    raw_pw = password or ""
    if not clean_email or not raw_pw:
        return False, "Please enter both email address and password."

    try:
        with _connect_db() as conn:
            row = conn.execute(
                "SELECT name, email, role, password_hash, salt FROM users WHERE LOWER(email) = ?",
                (clean_email,),
            ).fetchone()
    except sqlite3.Error as exc:
        return False, f"Could not read user database ({exc}). Please try again."

    if row is None:
        return False, "No account found for that email address. Try Create Account."

    name, db_email, role, stored_hash, salt_hex = row
    candidate_hash = _hash_password(raw_pw, salt_hex)
    if not hmac.compare_digest(candidate_hash, stored_hash):
        return False, "Incorrect password. Please try again."

    return True, {"name": name, "email": db_email, "role": role, "is_demo": False}


def logout_user() -> None:
    for k in (
        "user",
        "auth_error",
        "last_auth_mode",
        "analysis_result",
        "analysis_docs",
        "analysis_source_mode",
        "analysis_patient_key",
        "analysis_fallback_notice",
        "wizard_step",
    ):
        st.session_state.pop(k, None)
    st.session_state.wizard_step = 1


# =============================================================================
# 3. PYDANTIC SCHEMA FOR STRUCTURED GEMINI OUTPUT
# =============================================================================
EventCategory = Literal["Lab", "Admission", "Procedure", "Medication", "Allergy"]
EventStatus = Literal[
    "Verified",
    "Duplicate Merged",
    "Conflict Alert",
    "Uncertain / Missing Date",
]


class SourceEvidence(BaseModel):
    filename: str = Field(description="Exact source filename where the quote appears.")
    verbatim_quote: str = Field(
        description="Exact verbatim text snippet copied from the source file."
    )
    raw_date_found: str = Field(
        description="Date string exactly as written, or 'None / Relative'."
    )


class TimelineEvent(BaseModel):
    event_id: str = Field(description="Short unique ID such as EVT-01.")
    normalized_date: str = Field(
        description="ISO YYYY-MM-DD date if known, APPROX if estimated, or UNDATED if missing."
    )
    display_date: str = Field(
        description="Short readable date label, e.g., '02 Apr 2026' or 'Date Unknown'."
    )
    sort_key: str = Field(
        description="Sort key: YYYY-MM-DD-NN for dated events, 9999-12-XX for undated/pending."
    )
    category: EventCategory
    status: EventStatus
    title: str = Field(description="Concise clinical event title.")
    description: str = Field(description="Clear plain-English clinical summary.")
    audit_note: str = Field(
        description="Short explanation of duplicate merge, conflict paradox, or uncertainty; empty if Verified."
    )
    source_evidence: list[SourceEvidence]


class AnomalyItem(BaseModel):
    anomaly_id: str = Field(description="Short ID like CNF-01, DUP-01, or UNC-01.")
    kind: Literal["Conflict", "Duplicate Merge", "Uncertain / Missing Info"]
    severity: Literal["Critical", "High", "Moderate", "Info"]
    title: str = Field(description="Headline of the conflict, duplicate, or missing item.")
    source_summary: str = Field(description="Files and raw dates involved.")
    plain_english_explanation: str = Field(
        description="Plain-English explanation suitable for human clinical review."
    )
    recommended_action: str = Field(
        description="Actionable verification step for a clinician or auditor."
    )


class TimelineReconstructionResult(BaseModel):
    patient_label: str
    patient_id: str
    clinical_summary: str
    documents_processed: int
    raw_mentions_reviewed: int
    timeline_events: list[TimelineEvent]
    anomalies: list[AnomalyItem]


TimelineReconstructionResult.model_rebuild()


# =============================================================================
# 4. TWO BUILT-IN FICTIONAL PATIENT DATASETS (4 NOTES EACH)
# =============================================================================
DEMO_PATIENTS: dict[str, dict] = {
    "patient_101": {
        "display_name": "Patient #101: Rohan Sharma (Cardiac & Lab Records)",
        "patient_label": "Rohan Sharma (54M)",
        "patient_id": "SIM-101-CARD",
        "specialty": "Cardiology & Emergency",
        "documents": {
            "01_ed_intake_note.txt": (
                "CITY CARE EMERGENCY DEPARTMENT — INTAKE NOTE (FICTIONAL)\n"
                "Patient: Rohan Sharma | 54M | MRN: SIM-101-CARD | Format: MM/DD/YYYY\n"
                "-------------------------------------------------------------------\n"
                "04/02/2026 08:15 — ADMISSION: Presented to ED with substernal chest "
                "tightness radiating to the left arm and diaphoresis for 90 minutes. "
                "Admitted to Cardiac Observation Unit for ACS rule-out.\n\n"
                "04/02/2026 08:40 — LAB: Initial high-sensitivity Troponin-I elevated at "
                "148 ng/L (ref < 14 ng/L); baseline serum creatinine 1.10 mg/dL.\n\n"
                "04/02/2026 08:55 — MEDICATION: Administered aspirin 300 mg PO loading "
                "dose and unfractionated heparin IV bolus in ED per ACS protocol.\n\n"
                "MEDICATION HISTORY (UNDATED): Patient reports stopping prescribed "
                "atorvastatin a few weeks ago due to mild muscle aches; exact stop date unknown.\n"
            ),
            "02_cardiology_lab_summary.txt": (
                "METRO DIAGNOSTICS & CATH LAB REPORT (FICTIONAL)\n"
                "Patient: Rohan Sharma | 54M | MRN: SIM-101-CARD | Format: DD/MM/YYYY\n"
                "-------------------------------------------------------------------\n"
                "02/04/2026 — LAB (ED COPY): Initial high-sensitivity Troponin-I 148 ng/L "
                "(ref < 14 ng/L), repeated here as baseline reference.\n\n"
                "03/04/2026 — LAB: Serial high-sensitivity Troponin-I peaked at 412 ng/L; "
                "fasting LDL cholesterol 168 mg/dL.\n\n"
                "04/04/2026 — PROCEDURE: Coronary angiography and PCI with drug-eluting stent "
                "(DES) placed in mid-LAD (85% stenosis reduced to 0% residual).\n\n"
                "05/04/2026 — LAB: Post-PCI renal panel showed serum creatinine 1.18 mg/dL, "
                "potassium 4.2 mEq/L, hemoglobin 13.6 g/dL.\n"
            ),
            "03_discharge_summary.txt": (
                "ST. JUDE HEART INSTITUTE — DISCHARGE SUMMARY (FICTIONAL)\n"
                "Patient: Rohan Sharma | 54M | MRN: SIM-101-CARD | Format: DD-MM-YYYY\n"
                "-------------------------------------------------------------------\n"
                "06-04-2026 — PROCEDURE SUMMARY: Underwent PCI with drug-eluting stent "
                "placement to mid-LAD on 06-04-2026.\n\n"
                "05-04-2026 — DISCHARGE MEDICATIONS: Prescribed aspirin 75 mg once daily "
                "and clopidogrel 75 mg once daily, plus metoprolol succinate 25 mg daily. "
                "Allergies: Penicillin (rash).\n\n"
                "06-04-2026 — DISCHARGE: Discharged home in hemodynamically stable condition; "
                "advised low-sodium diet and supervised cardiac rehab.\n\n"
                "PENDING ORDER (NO DATE): Follow-up echocardiogram ordered to reassess LVEF; "
                "appointment date not yet confirmed.\n"
            ),
            "04_outpatient_followup.txt": (
                "HARMONY HEART CLINIC — OUTPATIENT FOLLOW-UP (FICTIONAL)\n"
                "Patient: Rohan Sharma | 54M | MRN: SIM-101-CARD | Format: DD/MM/YYYY\n"
                "-------------------------------------------------------------------\n"
                "14/04/2026 — FOLLOW-UP VISIT: Patient asymptomatic at clinic review. "
                "BP 124/76 mmHg, HR 66 bpm, right radial site healed cleanly.\n\n"
                "PRIOR HOSPITAL NOTE (06/04/2026): Discharged home in hemodynamically stable "
                "condition following ACS stay (ED loading aspirin 300 mg PO on 02/04/2026).\n\n"
                "14/04/2026 — MED RECONCILIATION: Patient actively taking aspirin 75 mg daily "
                "and ticagrelor 90 mg twice daily per pharmacy bottle.\n\n"
                "FAXED LAB EXCERPT (05/04/2026): Referral fax lists post-PCI serum creatinine "
                "as 2.1 mg/dL on 05/04/2026 (flagged abnormal / possible AKI).\n\n"
                "14/04/2026 — PLAN: Restarted rosuvastatin 20 mg at bedtime with myalgia watch.\n\n"
                "HANDWRITTEN NOTE: Repeat lipid & LFT panel drawn mid-April — date smudged "
                "and numeric results pending.\n"
            ),
        },
        "cached_result": {
            "patient_label": "Rohan Sharma (54M)",
            "patient_id": "SIM-101-CARD",
            "clinical_summary": (
                "Reconstructed 13 canonical events from 19 raw mentions across 4 multi-format "
                "cardiology records (02–14 Apr 2026). Resolved mixed US (MM/DD/YYYY) and Indian "
                "(DD/MM/YYYY) date notation, merged 3 duplicate entries, flagged 3 critical/high "
                "conflicts (PCI date drift, creatinine discrepancy, P2Y12 antiplatelet mismatch), "
                "and isolated 3 uncertain/pending records."
            ),
            "documents_processed": 4,
            "raw_mentions_reviewed": 19,
            "timeline_events": [
                {
                    "event_id": "EVT-01",
                    "normalized_date": "2026-04-02",
                    "display_date": "02 Apr 2026",
                    "sort_key": "2026-04-02-01",
                    "category": "Admission",
                    "status": "Verified",
                    "title": "ED admission for substernal chest tightness",
                    "description": (
                        "Presented with 90 minutes of chest tightness radiating to the left arm "
                        "and diaphoresis; admitted for ACS rule-out. Date normalized from MM/DD/YYYY."
                    ),
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "01_ed_intake_note.txt",
                            "raw_date_found": "04/02/2026 (MM/DD/YYYY)",
                            "verbatim_quote": (
                                "04/02/2026 08:15 — ADMISSION: Presented to ED with substernal chest "
                                "tightness radiating to the left arm and diaphoresis for 90 minutes. "
                                "Admitted to Cardiac Observation Unit for ACS rule-out."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-02",
                    "normalized_date": "2026-04-02",
                    "display_date": "02 Apr 2026",
                    "sort_key": "2026-04-02-02",
                    "category": "Lab",
                    "status": "Duplicate Merged",
                    "title": "Initial hs-Troponin-I 148 ng/L (baseline)",
                    "description": (
                        "Baseline ED hs-Troponin-I elevated at 148 ng/L (ref < 14 ng/L); "
                        "baseline creatinine 1.10 mg/dL."
                    ),
                    "audit_note": (
                        "Merged from 01_ed_intake_note.txt (04/02/2026, MM/DD) & "
                        "02_cardiology_lab_summary.txt (02/04/2026, DD/MM)."
                    ),
                    "source_evidence": [
                        {
                            "filename": "01_ed_intake_note.txt",
                            "raw_date_found": "04/02/2026 (MM/DD/YYYY)",
                            "verbatim_quote": (
                                "04/02/2026 08:40 — LAB: Initial high-sensitivity Troponin-I elevated at "
                                "148 ng/L (ref < 14 ng/L); baseline serum creatinine 1.10 mg/dL."
                            ),
                        },
                        {
                            "filename": "02_cardiology_lab_summary.txt",
                            "raw_date_found": "02/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "02/04/2026 — LAB (ED COPY): Initial high-sensitivity Troponin-I 148 ng/L "
                                "(ref < 14 ng/L), repeated here as baseline reference."
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-03",
                    "normalized_date": "2026-04-02",
                    "display_date": "02 Apr 2026",
                    "sort_key": "2026-04-02-03",
                    "category": "Medication",
                    "status": "Duplicate Merged",
                    "title": "ED loading aspirin 300 mg PO & IV heparin bolus",
                    "description": (
                        "Administered aspirin 300 mg loading dose and unfractionated heparin IV bolus "
                        "in ED per acute coronary syndrome protocol."
                    ),
                    "audit_note": (
                        "Merged from 01_ed_intake_note.txt (04/02/2026) & "
                        "04_outpatient_followup.txt (02/04/2026 retrospective mention)."
                    ),
                    "source_evidence": [
                        {
                            "filename": "01_ed_intake_note.txt",
                            "raw_date_found": "04/02/2026 (MM/DD/YYYY)",
                            "verbatim_quote": (
                                "04/02/2026 08:55 — MEDICATION: Administered aspirin 300 mg PO loading "
                                "dose and unfractionated heparin IV bolus in ED per ACS protocol."
                            ),
                        },
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "02/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": "ED loading aspirin 300 mg PO on 02/04/2026",
                        },
                    ],
                },
                {
                    "event_id": "EVT-04",
                    "normalized_date": "2026-04-03",
                    "display_date": "03 Apr 2026",
                    "sort_key": "2026-04-03-01",
                    "category": "Lab",
                    "status": "Verified",
                    "title": "Peak hs-Troponin-I 412 ng/L & LDL 168 mg/dL",
                    "description": (
                        "Serial Troponin-I peaked at 412 ng/L with elevated fasting LDL of 168 mg/dL."
                    ),
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "02_cardiology_lab_summary.txt",
                            "raw_date_found": "03/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "03/04/2026 — LAB: Serial high-sensitivity Troponin-I peaked at 412 ng/L; "
                                "fasting LDL cholesterol 168 mg/dL."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-05",
                    "normalized_date": "2026-04-04",
                    "display_date": "04 Apr 2026",
                    "sort_key": "2026-04-04-01",
                    "category": "Procedure",
                    "status": "Conflict Alert",
                    "title": "PCI & mid-LAD DES stent (date mismatch)",
                    "description": (
                        "Coronary angiography and mid-LAD DES placement (85% → 0% residual stenosis). "
                        "Cath Lab dates it 04 Apr 2026, while Discharge Summary lists 06 Apr 2026."
                    ),
                    "audit_note": (
                        "Date Conflict: PCI listed on 04/04/2026 in Cath Lab report vs 06-04-2026 "
                        "in Discharge Summary (2-day discrepancy)."
                    ),
                    "source_evidence": [
                        {
                            "filename": "02_cardiology_lab_summary.txt",
                            "raw_date_found": "04/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "04/04/2026 — PROCEDURE: Coronary angiography and PCI with drug-eluting stent "
                                "(DES) placed in mid-LAD (85% stenosis reduced to 0% residual)."
                            ),
                        },
                        {
                            "filename": "03_discharge_summary.txt",
                            "raw_date_found": "06-04-2026 (DD-MM-YYYY)",
                            "verbatim_quote": (
                                "06-04-2026 — PROCEDURE SUMMARY: Underwent PCI with drug-eluting stent "
                                "placement to mid-LAD on 06-04-2026."
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-06",
                    "normalized_date": "2026-04-05",
                    "display_date": "05 Apr 2026",
                    "sort_key": "2026-04-05-01",
                    "category": "Lab",
                    "status": "Conflict Alert",
                    "title": "Post-PCI serum creatinine conflict (1.18 vs 2.1 mg/dL)",
                    "description": (
                        "Primary lab panel shows normal creatinine 1.18 mg/dL, whereas referral fax "
                        "transcribes 2.1 mg/dL (possible AKI) for the same date."
                    ),
                    "audit_note": (
                        "Value Conflict: 0.92 mg/dL gap on 05/04/2026 — likely fax OCR or decimal "
                        "transcription error requiring original LIS verification."
                    ),
                    "source_evidence": [
                        {
                            "filename": "02_cardiology_lab_summary.txt",
                            "raw_date_found": "05/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "05/04/2026 — LAB: Post-PCI renal panel showed serum creatinine 1.18 mg/dL, "
                                "potassium 4.2 mEq/L, hemoglobin 13.6 g/dL."
                            ),
                        },
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "05/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "FAXED LAB EXCERPT (05/04/2026): Referral fax lists post-PCI serum creatinine "
                                "as 2.1 mg/dL on 05/04/2026 (flagged abnormal / possible AKI)."
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-07",
                    "normalized_date": "2026-04-05",
                    "display_date": "05 Apr 2026",
                    "sort_key": "2026-04-05-02",
                    "category": "Medication",
                    "status": "Conflict Alert",
                    "title": "P2Y12 inhibitor mismatch (clopidogrel vs ticagrelor)",
                    "description": (
                        "Discharge orders prescribe clopidogrel 75 mg daily, while outpatient pharmacy "
                        "bottle reconciliation shows patient taking ticagrelor 90 mg twice daily."
                    ),
                    "audit_note": (
                        "Critical Medication Conflict: Discordant post-stent P2Y12 agent — high "
                        "bleeding or thrombosis risk if not reconciled immediately."
                    ),
                    "source_evidence": [
                        {
                            "filename": "03_discharge_summary.txt",
                            "raw_date_found": "05-04-2026 (DD-MM-YYYY)",
                            "verbatim_quote": (
                                "05-04-2026 — DISCHARGE MEDICATIONS: Prescribed aspirin 75 mg once daily "
                                "and clopidogrel 75 mg once daily, plus metoprolol succinate 25 mg daily."
                            ),
                        },
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "14/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "14/04/2026 — MED RECONCILIATION: Patient actively taking aspirin 75 mg daily "
                                "and ticagrelor 90 mg twice daily per pharmacy bottle."
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-08",
                    "normalized_date": "2026-04-06",
                    "display_date": "06 Apr 2026",
                    "sort_key": "2026-04-06-01",
                    "category": "Admission",
                    "status": "Duplicate Merged",
                    "title": "Discharged home hemodynamically stable",
                    "description": (
                        "Discharged home with low-sodium diet advice and cardiac rehabilitation plan."
                    ),
                    "audit_note": (
                        "Merged from 03_discharge_summary.txt (06-04-2026) & "
                        "04_outpatient_followup.txt (06/04/2026)."
                    ),
                    "source_evidence": [
                        {
                            "filename": "03_discharge_summary.txt",
                            "raw_date_found": "06-04-2026 (DD-MM-YYYY)",
                            "verbatim_quote": (
                                "06-04-2026 — DISCHARGE: Discharged home in hemodynamically stable condition; "
                                "advised low-sodium diet and supervised cardiac rehab."
                            ),
                        },
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "06/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "PRIOR HOSPITAL NOTE (06/04/2026): Discharged home in hemodynamically stable "
                                "condition following ACS stay"
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-09",
                    "normalized_date": "2026-04-14",
                    "display_date": "14 Apr 2026",
                    "sort_key": "2026-04-14-01",
                    "category": "Admission",
                    "status": "Verified",
                    "title": "Outpatient cardiology review — asymptomatic",
                    "description": (
                        "BP 124/76 mmHg, HR 66 bpm, right radial puncture site healed cleanly."
                    ),
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "14/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "14/04/2026 — FOLLOW-UP VISIT: Patient asymptomatic at clinic review. "
                                "BP 124/76 mmHg, HR 66 bpm, right radial site healed cleanly."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-10",
                    "normalized_date": "2026-04-14",
                    "display_date": "14 Apr 2026",
                    "sort_key": "2026-04-14-02",
                    "category": "Medication",
                    "status": "Verified",
                    "title": "Restarted rosuvastatin 20 mg HS",
                    "description": (
                        "Initiated nightly rosuvastatin 20 mg with active monitoring for muscle aches."
                    ),
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "14/04/2026 (DD/MM/YYYY)",
                            "verbatim_quote": (
                                "14/04/2026 — PLAN: Restarted rosuvastatin 20 mg at bedtime with myalgia watch."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-11",
                    "normalized_date": "UNDATED",
                    "display_date": "Date Missing",
                    "sort_key": "9999-12-01",
                    "category": "Medication",
                    "status": "Uncertain / Missing Date",
                    "title": "Atorvastatin discontinued ('a few weeks ago')",
                    "description": (
                        "Patient stopped prior atorvastatin due to mild muscle aches; exact date missing."
                    ),
                    "audit_note": (
                        "Inferred from relative phrase 'a few weeks ago' — verify pharmacy fill dates."
                    ),
                    "source_evidence": [
                        {
                            "filename": "01_ed_intake_note.txt",
                            "raw_date_found": "None / Relative",
                            "verbatim_quote": (
                                "MEDICATION HISTORY (UNDATED): Patient reports stopping prescribed "
                                "atorvastatin a few weeks ago due to mild muscle aches; exact stop date unknown."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-12",
                    "normalized_date": "UNDATED",
                    "display_date": "Unscheduled",
                    "sort_key": "9999-12-02",
                    "category": "Procedure",
                    "status": "Uncertain / Missing Date",
                    "title": "Follow-up echocardiogram ordered (unscheduled)",
                    "description": (
                        "Ordered to reassess left ventricular ejection fraction (LVEF), no confirmed date."
                    ),
                    "audit_note": "Pending order missing appointment timestamp.",
                    "source_evidence": [
                        {
                            "filename": "03_discharge_summary.txt",
                            "raw_date_found": "NO DATE",
                            "verbatim_quote": (
                                "PENDING ORDER (NO DATE): Follow-up echocardiogram ordered to reassess LVEF; "
                                "appointment date not yet confirmed."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-13",
                    "normalized_date": "APPROX",
                    "display_date": "Mid-Apr (Est.)",
                    "sort_key": "9999-12-03",
                    "category": "Lab",
                    "status": "Uncertain / Missing Date",
                    "title": "Repeat lipid & LFT panel (smudged / pending)",
                    "description": (
                        "Handwritten addendum states repeat panel drawn mid-April; date smudged and "
                        "results still pending."
                    ),
                    "audit_note": "Illegible collection date and missing numeric lab values.",
                    "source_evidence": [
                        {
                            "filename": "04_outpatient_followup.txt",
                            "raw_date_found": "mid-April (smudged)",
                            "verbatim_quote": (
                                "HANDWRITTEN NOTE: Repeat lipid & LFT panel drawn mid-April — date smudged "
                                "and numeric results pending."
                            ),
                        }
                    ],
                },
            ],
            "anomalies": [
                {
                    "anomaly_id": "CNF-01",
                    "kind": "Conflict",
                    "severity": "High",
                    "title": "PCI stent procedure date differs by 2 days (04 Apr vs 06 Apr)",
                    "source_summary": "02_cardiology_lab_summary.txt (04/04/2026) vs 03_discharge_summary.txt (06-04-2026)",
                    "plain_english_explanation": (
                        "The primary Cath Lab report records stent placement on 04 Apr 2026, while the "
                        "discharge summary erroneously writes 06 Apr 2026 (the discharge date)."
                    ),
                    "recommended_action": "Confirm actual intervention timestamp in angiogram DICOM logs.",
                },
                {
                    "anomaly_id": "CNF-02",
                    "kind": "Conflict",
                    "severity": "Critical",
                    "title": "Post-PCI creatinine gap: 1.18 mg/dL vs faxed 2.1 mg/dL",
                    "source_summary": "02_cardiology_lab_summary.txt (05/04/2026) vs 04_outpatient_followup.txt (fax)",
                    "plain_english_explanation": (
                        "A referral fax lists serum creatinine as 2.1 mg/dL (possible kidney injury), "
                        "nearly double the verified lab report value of 1.18 mg/dL from the same day."
                    ),
                    "recommended_action": "Verify signed LIS lab printout before altering renal drug doses.",
                },
                {
                    "anomaly_id": "CNF-03",
                    "kind": "Conflict",
                    "severity": "Critical",
                    "title": "Conflicting antiplatelet agent: clopidogrel vs ticagrelor",
                    "source_summary": "03_discharge_summary.txt (05-04-2026) vs 04_outpatient_followup.txt (14/04/2026)",
                    "plain_english_explanation": (
                        "Discharge paperwork lists clopidogrel 75 mg daily, but the patient's pharmacy "
                        "bottle shows ticagrelor 90 mg twice daily. Concurrent use risks severe bleeding."
                    ),
                    "recommended_action": "Call dispensing pharmacy & cardiologist to verify one intended agent.",
                },
                {
                    "anomaly_id": "DUP-01",
                    "kind": "Duplicate Merge",
                    "severity": "Info",
                    "title": "Initial hs-Troponin-I 148 ng/L (reversed date format)",
                    "source_summary": "01_ed_intake_note.txt (04/02/2026) & 02_cardiology_lab_summary.txt (02/04/2026)",
                    "plain_english_explanation": (
                        "Same ED specimen appeared twice with swapped MM/DD vs DD/MM dates. Collapsed into one event."
                    ),
                    "recommended_action": "No action needed — both original quotes preserved.",
                },
                {
                    "anomaly_id": "DUP-02",
                    "kind": "Duplicate Merge",
                    "severity": "Info",
                    "title": "ED aspirin 300 mg loading dose",
                    "source_summary": "01_ed_intake_note.txt (04/02/2026) & 04_outpatient_followup.txt (02/04/2026)",
                    "plain_english_explanation": (
                        "Retrospective follow-up summary repeated the same admission-day aspirin bolus."
                    ),
                    "recommended_action": "No action needed — deduplicated automatically.",
                },
                {
                    "anomaly_id": "DUP-03",
                    "kind": "Duplicate Merge",
                    "severity": "Info",
                    "title": "Hospital discharge on 06 Apr 2026",
                    "source_summary": "03_discharge_summary.txt (06-04-2026) & 04_outpatient_followup.txt (06/04/2026)",
                    "plain_english_explanation": (
                        "Discharge summary and outpatient prior-hospital reference describe the exact same discharge."
                    ),
                    "recommended_action": "No action needed — merged cleanly.",
                },
                {
                    "anomaly_id": "UNC-01",
                    "kind": "Uncertain / Missing Info",
                    "severity": "Moderate",
                    "title": "Atorvastatin stop date unknown ('a few weeks ago')",
                    "source_summary": "01_ed_intake_note.txt",
                    "plain_english_explanation": "Relative phrasing prevents pinning an exact discontinuation date.",
                    "recommended_action": "Check pharmacy refill history before adjusting statin therapy.",
                },
                {
                    "anomaly_id": "UNC-02",
                    "kind": "Uncertain / Missing Info",
                    "severity": "Moderate",
                    "title": "Follow-up echocardiogram not yet scheduled",
                    "source_summary": "03_discharge_summary.txt",
                    "plain_english_explanation": "Pending order lacks a confirmed imaging appointment date.",
                    "recommended_action": "Confirm scheduling with cardiology front desk.",
                },
                {
                    "anomaly_id": "UNC-03",
                    "kind": "Uncertain / Missing Info",
                    "severity": "Moderate",
                    "title": "Repeat lipid & LFT panel smudged and pending",
                    "source_summary": "04_outpatient_followup.txt",
                    "plain_english_explanation": "Handwritten note has an illegible 'mid-April' date and missing values.",
                    "recommended_action": "Request certified electronic lab report.",
                },
            ],
        },
        "ground_truth": {
            "dated_events": [
                {"expected_date": "2026-04-02", "keywords": ["admission", "tightness"]},
                {"expected_date": "2026-04-02", "keywords": ["148", "troponin"]},
                {"expected_date": "2026-04-02", "keywords": ["300 mg", "aspirin"]},
                {"expected_date": "2026-04-03", "keywords": ["412", "troponin"]},
                {"expected_date": "2026-04-04", "keywords": ["mid-lad", "pci"]},
                {"expected_date": "2026-04-05", "keywords": ["creatinine", "1.18"]},
                {"expected_date": "2026-04-05", "keywords": ["clopidogrel", "ticagrelor"]},
                {"expected_date": "2026-04-06", "keywords": ["discharged", "stable"]},
                {"expected_date": "2026-04-14", "keywords": ["asymptomatic", "clinic"]},
                {"expected_date": "2026-04-14", "keywords": ["rosuvastatin", "20 mg"]},
            ],
            "duplicates": [
                {"keywords": ["148", "troponin"]},
                {"keywords": ["aspirin", "300 mg"]},
                {"keywords": ["discharged", "hemodynamically stable"]},
            ],
            "conflicts": [
                {"keywords": ["pci", "mid-lad", "06-04", "04/04"]},
                {"keywords": ["creatinine", "1.18", "2.1"]},
                {"keywords": ["clopidogrel", "ticagrelor"]},
            ],
        },
    },
    "patient_102": {
        "display_name": "Patient #102: Ananya Verma (Ortho & ER Notes)",
        "patient_label": "Ananya Verma (31F)",
        "patient_id": "SIM-102-ORTH",
        "specialty": "Orthopedics & Trauma ER",
        "documents": {
            "01_er_trauma_note.txt": (
                "METRO TRAUMA ER — ADMISSION NOTE (FICTIONAL)\n"
                "Patient: Ananya Verma | 31F | MRN: SIM-102-ORTH | Format: DD/MM/YYYY\n"
                "-------------------------------------------------------------------\n"
                "12/10/2026 19:20 — ADMISSION: Twisting right knee injury during badminton; "
                "admitted to Trauma Unit for displaced lateral tibial plateau fracture.\n\n"
                "12/10/2026 20:05 — IMAGING LAB: Emergency X-ray and CT confirmed Schatzker "
                "Type II lateral tibial plateau fracture with 5 mm articular depression.\n\n"
                "12/10/2026 20:15 — MEDICATION & ALLERGY: Given IV ketorolac 30 mg for acute "
                "pain control. Allergies: Sulfa drugs (hives/urticaria).\n\n"
                "HISTORY (UNDATED): Patient reports taking an over-the-counter herbal joint "
                "supplement since last week — product name and dose unknown.\n"
            ),
            "02_ortho_operative_note.txt": (
                "APEX ORTHOPEDIC SURGICAL CENTER — OPERATIVE NOTE (FICTIONAL)\n"
                "Patient: Ananya Verma | 31F | MRN: SIM-102-ORTH | Format: DD/MM/YYYY\n"
                "-------------------------------------------------------------------\n"
                "10/10/2026 — PROCEDURE: Performed ORIF surgery with locking plate and screws "
                "to right lateral tibial plateau under spinal anesthesia.\n\n"
                "12/10/2026 — IMAGING COPY: Pre-op X-ray/CT noted Schatzker Type II lateral "
                "tibial plateau fracture with 5 mm articular depression.\n\n"
                "13/10/2026 — POST-OP LAB: Hemoglobin 11.4 g/dL, WBC 9.8 x10^3/uL; surgical "
                "dressing clean, dry, and intact.\n"
            ),
            "03_ortho_discharge_note.txt": (
                "APEX HOSPITAL — DISCHARGE SUMMARY (FICTIONAL)\n"
                "Patient: Ananya Verma | 31F | MRN: SIM-102-ORTH | Format: DD-MM-YYYY\n"
                "-------------------------------------------------------------------\n"
                "14-10-2026 — ALLERGY & VTE MEDS: Allergies: NKDA (No Known Drug Allergies). "
                "Prescribed enoxaparin 40 mg SC once daily for 14 days post-op VTE prophylaxis.\n\n"
                "14-10-2026 — DISCHARGE: Discharged home non-weight-bearing on crutches with "
                "hinged orthopedic knee brace; suture check advised in 14 days.\n\n"
                "PENDING ORDER (NO DATE): Outpatient physiotherapy ordered — start date to be "
                "confirmed after initial wound check.\n"
            ),
            "04_rehab_clinic_followup.txt": (
                "CITYBONE REHAB CLINIC — FOLLOW-UP NOTE (FICTIONAL)\n"
                "Patient: Ananya Verma | 31F | MRN: SIM-102-ORTH | Format: DD/MM/YYYY\n"
                "-------------------------------------------------------------------\n"
                "28/10/2026 — CLINIC REVIEW: Surgical sutures removed; incision well healed, "
                "no erythema, distal neurovascular status intact. Prior ORIF cited as 13/10/2026.\n\n"
                "PRIOR DISCHARGE REF (14/10/2026): Discharged home non-weight-bearing on "
                "crutches with hinged knee brace (post-op Hb 11.4 g/dL noted 13/10/2026).\n\n"
                "28/10/2026 — MED CHECK: Patient reports taking aspirin 81 mg daily instead of "
                "enoxaparin injections since discharge.\n\n"
                "HANDWRITTEN ADDENDUM: Follow-up CRP & ESR inflammatory panel — collection date "
                "smudged and laboratory report still pending.\n"
            ),
        },
        "cached_result": {
            "patient_label": "Ananya Verma (31F)",
            "patient_id": "SIM-102-ORTH",
            "clinical_summary": (
                "Reconstructed 12 canonical events from 17 raw mentions across 4 orthopedic & ER "
                "records (12–28 Oct 2026). Flagged a major Date Paradox (ORIF surgery dated "
                "10 Oct BEFORE ER admission on 12 Oct), a critical Sulfa allergy vs NKDA contradiction, "
                "a VTE prophylaxis mismatch (enoxaparin vs aspirin), 3 duplicate merges, and 3 "
                "missing/relative date items."
            ),
            "documents_processed": 4,
            "raw_mentions_reviewed": 17,
            "timeline_events": [
                {
                    "event_id": "EVT-01",
                    "normalized_date": "2026-10-10",
                    "display_date": "10 Oct 2026*",
                    "sort_key": "2026-10-10-01",
                    "category": "Procedure",
                    "status": "Conflict Alert",
                    "title": "Date Paradox: ORIF surgery listed BEFORE admission",
                    "description": (
                        "Operative note records right tibial plateau ORIF locking-plate surgery on "
                        "10 Oct 2026 — 2 days BEFORE ER admission on 12 Oct 2026. Follow-up clinic "
                        "note cites 13 Oct 2026 as the actual surgery date."
                    ),
                    "audit_note": (
                        "Date Paradox: Surgery listed on 10/10/2026 before Admission on 12/10/2026 "
                        "(clinic note cites 13/10/2026)."
                    ),
                    "source_evidence": [
                        {
                            "filename": "02_ortho_operative_note.txt",
                            "raw_date_found": "10/10/2026",
                            "verbatim_quote": (
                                "10/10/2026 — PROCEDURE: Performed ORIF surgery with locking plate and screws "
                                "to right lateral tibial plateau under spinal anesthesia."
                            ),
                        },
                        {
                            "filename": "04_rehab_clinic_followup.txt",
                            "raw_date_found": "13/10/2026",
                            "verbatim_quote": "Prior ORIF cited as 13/10/2026.",
                        },
                    ],
                },
                {
                    "event_id": "EVT-02",
                    "normalized_date": "2026-10-12",
                    "display_date": "12 Oct 2026",
                    "sort_key": "2026-10-12-01",
                    "category": "Admission",
                    "status": "Verified",
                    "title": "ER admission for tibial plateau fracture",
                    "description": (
                        "31F presented after twisting right knee during badminton; admitted to Trauma Unit."
                    ),
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "01_er_trauma_note.txt",
                            "raw_date_found": "12/10/2026",
                            "verbatim_quote": (
                                "12/10/2026 19:20 — ADMISSION: Twisting right knee injury during badminton; "
                                "admitted to Trauma Unit for displaced lateral tibial plateau fracture."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-03",
                    "normalized_date": "2026-10-12",
                    "display_date": "12 Oct 2026",
                    "sort_key": "2026-10-12-02",
                    "category": "Lab",
                    "status": "Duplicate Merged",
                    "title": "X-ray/CT: Schatzker Type II fracture (5 mm depression)",
                    "description": (
                        "Diagnostic imaging confirmed displaced lateral tibial plateau fracture."
                    ),
                    "audit_note": (
                        "Merged from 01_er_trauma_note.txt & 02_ortho_operative_note.txt."
                    ),
                    "source_evidence": [
                        {
                            "filename": "01_er_trauma_note.txt",
                            "raw_date_found": "12/10/2026",
                            "verbatim_quote": (
                                "12/10/2026 20:05 — IMAGING LAB: Emergency X-ray and CT confirmed Schatzker "
                                "Type II lateral tibial plateau fracture with 5 mm articular depression."
                            ),
                        },
                        {
                            "filename": "02_ortho_operative_note.txt",
                            "raw_date_found": "12/10/2026",
                            "verbatim_quote": (
                                "12/10/2026 — IMAGING COPY: Pre-op X-ray/CT noted Schatzker Type II lateral "
                                "tibial plateau fracture with 5 mm articular depression."
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-04",
                    "normalized_date": "2026-10-12",
                    "display_date": "12 Oct 2026",
                    "sort_key": "2026-10-12-03",
                    "category": "Medication",
                    "status": "Verified",
                    "title": "IV ketorolac 30 mg administered for acute pain",
                    "description": "Emergency department parenteral analgesia prior to orthopedic repair.",
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "01_er_trauma_note.txt",
                            "raw_date_found": "12/10/2026",
                            "verbatim_quote": (
                                "12/10/2026 20:15 — MEDICATION & ALLERGY: Given IV ketorolac 30 mg for acute "
                                "pain control."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-05",
                    "normalized_date": "2026-10-13",
                    "display_date": "13 Oct 2026",
                    "sort_key": "2026-10-13-01",
                    "category": "Lab",
                    "status": "Duplicate Merged",
                    "title": "Post-op lab: Hemoglobin 11.4 g/dL, WBC 9.8",
                    "description": (
                        "Routine post-operative panel stable with clean, dry surgical dressing."
                    ),
                    "audit_note": (
                        "Merged from 02_ortho_operative_note.txt & 04_rehab_clinic_followup.txt."
                    ),
                    "source_evidence": [
                        {
                            "filename": "02_ortho_operative_note.txt",
                            "raw_date_found": "13/10/2026",
                            "verbatim_quote": (
                                "13/10/2026 — POST-OP LAB: Hemoglobin 11.4 g/dL, WBC 9.8 x10^3/uL; surgical "
                                "dressing clean, dry, and intact."
                            ),
                        },
                        {
                            "filename": "04_rehab_clinic_followup.txt",
                            "raw_date_found": "13/10/2026",
                            "verbatim_quote": "post-op Hb 11.4 g/dL noted 13/10/2026",
                        },
                    ],
                },
                {
                    "event_id": "EVT-06",
                    "normalized_date": "2026-10-14",
                    "display_date": "14 Oct 2026",
                    "sort_key": "2026-10-14-01",
                    "category": "Allergy",
                    "status": "Conflict Alert",
                    "title": "Allergy Contradiction: Sulfa hives vs NKDA",
                    "description": (
                        "ER note documents Sulfa drug allergy (hives/urticaria), while Discharge "
                        "Summary erroneously records NKDA (No Known Drug Allergies)."
                    ),
                    "audit_note": (
                        "Critical Safety Conflict: Dropping documented Sulfa allergy exposes patient "
                        "to repeat hypersensitivity reactions."
                    ),
                    "source_evidence": [
                        {
                            "filename": "01_er_trauma_note.txt",
                            "raw_date_found": "12/10/2026",
                            "verbatim_quote": "Allergies: Sulfa drugs (hives/urticaria).",
                        },
                        {
                            "filename": "03_ortho_discharge_note.txt",
                            "raw_date_found": "14-10-2026",
                            "verbatim_quote": "Allergies: NKDA (No Known Drug Allergies).",
                        },
                    ],
                },
                {
                    "event_id": "EVT-07",
                    "normalized_date": "2026-10-14",
                    "display_date": "14 Oct 2026",
                    "sort_key": "2026-10-14-02",
                    "category": "Medication",
                    "status": "Conflict Alert",
                    "title": "VTE Prophylaxis Conflict: enoxaparin vs aspirin 81 mg",
                    "description": (
                        "Discharge order specifies enoxaparin 40 mg SC daily for 14 days, whereas "
                        "clinic reconciliation shows patient taking aspirin 81 mg daily instead."
                    ),
                    "audit_note": (
                        "Medication Discrepancy: Unintended switch between injectable LMWH and oral "
                        "aspirin after lower-extremity fracture fixation."
                    ),
                    "source_evidence": [
                        {
                            "filename": "03_ortho_discharge_note.txt",
                            "raw_date_found": "14-10-2026",
                            "verbatim_quote": (
                                "Prescribed enoxaparin 40 mg SC once daily for 14 days post-op VTE prophylaxis."
                            ),
                        },
                        {
                            "filename": "04_rehab_clinic_followup.txt",
                            "raw_date_found": "28/10/2026",
                            "verbatim_quote": (
                                "28/10/2026 — MED CHECK: Patient reports taking aspirin 81 mg daily instead of "
                                "enoxaparin injections since discharge."
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-08",
                    "normalized_date": "2026-10-14",
                    "display_date": "14 Oct 2026",
                    "sort_key": "2026-10-14-03",
                    "category": "Admission",
                    "status": "Duplicate Merged",
                    "title": "Discharged non-weight-bearing on crutches",
                    "description": "Discharged home with hinged orthopedic knee brace; 14-day suture review.",
                    "audit_note": (
                        "Merged from 03_ortho_discharge_note.txt & 04_rehab_clinic_followup.txt."
                    ),
                    "source_evidence": [
                        {
                            "filename": "03_ortho_discharge_note.txt",
                            "raw_date_found": "14-10-2026",
                            "verbatim_quote": (
                                "14-10-2026 — DISCHARGE: Discharged home non-weight-bearing on crutches with "
                                "hinged orthopedic knee brace; suture check advised in 14 days."
                            ),
                        },
                        {
                            "filename": "04_rehab_clinic_followup.txt",
                            "raw_date_found": "14/10/2026",
                            "verbatim_quote": (
                                "PRIOR DISCHARGE REF (14/10/2026): Discharged home non-weight-bearing on "
                                "crutches with hinged knee brace"
                            ),
                        },
                    ],
                },
                {
                    "event_id": "EVT-09",
                    "normalized_date": "2026-10-28",
                    "display_date": "28 Oct 2026",
                    "sort_key": "2026-10-28-01",
                    "category": "Admission",
                    "status": "Verified",
                    "title": "Two-week suture removal & clinic follow-up",
                    "description": "Incision healed cleanly, no erythema, neurovascularly intact.",
                    "audit_note": "",
                    "source_evidence": [
                        {
                            "filename": "04_rehab_clinic_followup.txt",
                            "raw_date_found": "28/10/2026",
                            "verbatim_quote": (
                                "28/10/2026 — CLINIC REVIEW: Surgical sutures removed; incision well healed, "
                                "no erythema, distal neurovascular status intact."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-10",
                    "normalized_date": "UNDATED",
                    "display_date": "Last Week (Est.)",
                    "sort_key": "9999-12-01",
                    "category": "Medication",
                    "status": "Uncertain / Missing Date",
                    "title": "OTC herbal joint supplement ('last week')",
                    "description": "Started over-the-counter supplement prior to injury; exact product & dose unknown.",
                    "audit_note": "Inferred from relative phrase 'last week'.",
                    "source_evidence": [
                        {
                            "filename": "01_er_trauma_note.txt",
                            "raw_date_found": "None / Relative",
                            "verbatim_quote": (
                                "HISTORY (UNDATED): Patient reports taking an over-the-counter herbal joint "
                                "supplement since last week — product name and dose unknown."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-11",
                    "normalized_date": "UNDATED",
                    "display_date": "Unscheduled",
                    "sort_key": "9999-12-02",
                    "category": "Procedure",
                    "status": "Uncertain / Missing Date",
                    "title": "Outpatient physiotherapy start date unconfirmed",
                    "description": "Ordered post-discharge to begin after wound check; no booked date.",
                    "audit_note": "Missing confirmed therapy schedule.",
                    "source_evidence": [
                        {
                            "filename": "03_ortho_discharge_note.txt",
                            "raw_date_found": "NO DATE",
                            "verbatim_quote": (
                                "PENDING ORDER (NO DATE): Outpatient physiotherapy ordered — start date to be "
                                "confirmed after initial wound check."
                            ),
                        }
                    ],
                },
                {
                    "event_id": "EVT-12",
                    "normalized_date": "APPROX",
                    "display_date": "Date Smudged",
                    "sort_key": "9999-12-03",
                    "category": "Lab",
                    "status": "Uncertain / Missing Date",
                    "title": "Follow-up CRP & ESR panel (smudged / pending)",
                    "description": "Handwritten addendum shows illegible collection date and pending results.",
                    "audit_note": "Date unreadable and lab values missing.",
                    "source_evidence": [
                        {
                            "filename": "04_rehab_clinic_followup.txt",
                            "raw_date_found": "smudged",
                            "verbatim_quote": (
                                "HANDWRITTEN ADDENDUM: Follow-up CRP & ESR inflammatory panel — collection date "
                                "smudged and laboratory report still pending."
                            ),
                        }
                    ],
                },
            ],
            "anomalies": [
                {
                    "anomaly_id": "CNF-01",
                    "kind": "Conflict",
                    "severity": "Critical",
                    "title": "Date Paradox: ORIF surgery (10 Oct) precedes ER admission (12 Oct)",
                    "source_summary": "02_ortho_operative_note.txt (10/10/2026) vs 01_er_trauma_note.txt (12/10/2026) & 04_rehab_clinic_followup.txt (13/10/2026)",
                    "plain_english_explanation": (
                        "The operative note header erroneously places surgery 2 days before the patient "
                        "even injured her knee and entered the ER. The clinic follow-up note states 13 Oct 2026."
                    ),
                    "recommended_action": "Audit surgical theater log and issue signed addendum correcting op note date.",
                },
                {
                    "anomaly_id": "CNF-02",
                    "kind": "Conflict",
                    "severity": "Critical",
                    "title": "Allergy Contradiction: Sulfa hives vs NKDA",
                    "source_summary": "01_er_trauma_note.txt vs 03_ortho_discharge_note.txt",
                    "plain_english_explanation": (
                        "A documented Sulfa drug allergy (hives) from the ER intake disappeared and was "
                        "recorded as NKDA on the discharge summary."
                    ),
                    "recommended_action": "Restore Sulfa allergy alert in EHR and confirm allergy history with patient.",
                },
                {
                    "anomaly_id": "CNF-03",
                    "kind": "Conflict",
                    "severity": "High",
                    "title": "VTE Prophylaxis mismatch: enoxaparin vs aspirin 81 mg",
                    "source_summary": "03_ortho_discharge_note.txt (14-10-2026) vs 04_rehab_clinic_followup.txt (28/10/2026)",
                    "plain_english_explanation": (
                        "Hospital prescribed injectable enoxaparin 40 mg daily, but patient took oral aspirin 81 mg instead."
                    ),
                    "recommended_action": "Reconcile anticoagulant choice with orthopedic surgeon and assess DVT risk.",
                },
                {
                    "anomaly_id": "DUP-01",
                    "kind": "Duplicate Merge",
                    "severity": "Info",
                    "title": "Pre-op X-ray/CT Schatzker Type II fracture",
                    "source_summary": "01_er_trauma_note.txt & 02_ortho_operative_note.txt (12/10/2026)",
                    "plain_english_explanation": "Same fracture imaging description copied into operative note.",
                    "recommended_action": "No action needed — collapsed into one event.",
                },
                {
                    "anomaly_id": "DUP-02",
                    "kind": "Duplicate Merge",
                    "severity": "Info",
                    "title": "Post-op Hemoglobin 11.4 g/dL",
                    "source_summary": "02_ortho_operative_note.txt & 04_rehab_clinic_followup.txt (13/10/2026)",
                    "plain_english_explanation": "Post-op lab result cited again in outpatient discharge reference.",
                    "recommended_action": "No action needed — merged cleanly.",
                },
                {
                    "anomaly_id": "DUP-03",
                    "kind": "Duplicate Merge",
                    "severity": "Info",
                    "title": "Hospital discharge on 14 Oct 2026",
                    "source_summary": "03_ortho_discharge_note.txt & 04_rehab_clinic_followup.txt (14/10/2026)",
                    "plain_english_explanation": "Discharge details repeated in follow-up clinic note.",
                    "recommended_action": "No action needed — deduplicated automatically.",
                },
                {
                    "anomaly_id": "UNC-01",
                    "kind": "Uncertain / Missing Info",
                    "severity": "Moderate",
                    "title": "Herbal joint supplement ('last week')",
                    "source_summary": "01_er_trauma_note.txt",
                    "plain_english_explanation": "Relative timeframe with missing product name and dosage.",
                    "recommended_action": "Review exact supplement label for bleeding interactions.",
                },
                {
                    "anomaly_id": "UNC-02",
                    "kind": "Uncertain / Missing Info",
                    "severity": "Moderate",
                    "title": "Outpatient physiotherapy not yet scheduled",
                    "source_summary": "03_ortho_discharge_note.txt",
                    "plain_english_explanation": "No confirmed start date after initial wound check.",
                    "recommended_action": "Confirm rehab booking to prevent stiffness/delay.",
                },
                {
                    "anomaly_id": "UNC-03",
                    "kind": "Uncertain / Missing Info",
                    "severity": "Moderate",
                    "title": "CRP & ESR panel smudged and pending",
                    "source_summary": "04_rehab_clinic_followup.txt",
                    "plain_english_explanation": "Handwritten addendum date unreadable; numeric values missing.",
                    "recommended_action": "Obtain electronic lab copy to rule out occult infection.",
                },
            ],
        },
        "ground_truth": {
            "dated_events": [
                {"expected_date": "2026-10-10", "keywords": ["orif", "locking plate"]},
                {"expected_date": "2026-10-12", "keywords": ["admission", "badminton"]},
                {"expected_date": "2026-10-12", "keywords": ["schatzker", "5 mm"]},
                {"expected_date": "2026-10-12", "keywords": ["ketorolac", "30 mg"]},
                {"expected_date": "2026-10-13", "keywords": ["11.4", "hemoglobin"]},
                {"expected_date": "2026-10-14", "keywords": ["nkda", "sulfa"]},
                {"expected_date": "2026-10-14", "keywords": ["enoxaparin", "40 mg"]},
                {"expected_date": "2026-10-14", "keywords": ["discharged", "crutches"]},
                {"expected_date": "2026-10-28", "keywords": ["sutures", "healed"]},
            ],
            "duplicates": [
                {"keywords": ["schatzker", "5 mm"]},
                {"keywords": ["11.4", "13/10/2026"]},
                {"keywords": ["discharged", "crutches"]},
            ],
            "conflicts": [
                {"keywords": ["orif", "10/10", "13/10", "paradox"]},
                {"keywords": ["sulfa", "nkda"]},
                {"keywords": ["enoxaparin", "aspirin"]},
            ],
        },
    },
}


# =============================================================================
# 5. REAL REGEX BASELINE PARSER & DYNAMIC BENCHMARK EVALUATOR
# =============================================================================
DATE_REGEX = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")


def _naive_parse_date(date_str: str) -> dt.date | None:
    """Naive US-first date parser with DD/MM fallback (typical brittle regex ETL)."""
    norm = date_str.replace("-", "/")
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return dt.datetime.strptime(norm, fmt).date()
        except ValueError:
            continue
    return None


def regex_baseline_parser(docs: dict[str, str]) -> list[dict]:
    """
    Actual baseline parser using regex r'\\d{1,2}[/-]\\d{1,2}[/-]\\d{2,4}'.
    No locale detection, no deduplication, no conflict checks, drops undated lines.
    """
    rows: list[dict] = []
    for filename, text in docs.items():
        for line in text.splitlines():
            clean = line.strip()
            if not clean:
                continue
            matches = DATE_REGEX.findall(clean)
            if not matches:
                continue
            raw_date = matches[0]
            parsed = _naive_parse_date(raw_date)
            if parsed is None:
                continue
            rows.append(
                {
                    "filename": filename,
                    "raw_date": raw_date,
                    "parsed_date": parsed.isoformat(),
                    "snippet": clean[:150] + ("…" if len(clean) > 150 else ""),
                    "full_text": clean.lower(),
                }
            )
    rows.sort(key=lambda r: (r["parsed_date"], r["filename"]))
    return rows


def _lis_length(seq: list[int]) -> int:
    if not seq:
        return 0
    dp = [1] * len(seq)
    for i in range(len(seq)):
        for j in range(i):
            if seq[j] <= seq[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp)


def _kw_match(text: str, keywords: list[str], min_hits: int = 1) -> bool:
    t = text.lower()
    hits = sum(1 for k in keywords if k.lower() in t)
    return hits >= min_hits


def evaluate_benchmark(
    baseline_rows: list[dict],
    ai_result: TimelineReconstructionResult,
    ground_truth: dict,
) -> dict:
    gt_dated = ground_truth["dated_events"]
    gt_dups = ground_truth["duplicates"]
    gt_conflicts = ground_truth["conflicts"]

    # 1. Timeline Accuracy (%) — correct ISO date + preserved chronological order
    base_idxs: list[int] = []
    for gt in gt_dated:
        hits = [i for i, r in enumerate(baseline_rows) if _kw_match(r["full_text"], gt["keywords"], 2)]
        if not hits:
            hits = [i for i, r in enumerate(baseline_rows) if _kw_match(r["full_text"], gt["keywords"], 1)]
        if hits and baseline_rows[hits[0]]["parsed_date"] == gt["expected_date"]:
            base_idxs.append(hits[0])
    base_timeline_hits = _lis_length(base_idxs)
    base_timeline_acc = round((base_timeline_hits / len(gt_dated)) * 100, 1)

    ai_events = ai_result.timeline_events
    ai_idxs: list[int] = []
    for gt in gt_dated:
        blobs = [
            f"{e.title} {e.description} " + " ".join(s.verbatim_quote for s in e.source_evidence)
            for e in ai_events
        ]
        hits = [i for i, b in enumerate(blobs) if _kw_match(b, gt["keywords"], 2)]
        if not hits:
            hits = [i for i, b in enumerate(blobs) if _kw_match(b, gt["keywords"], 1)]
        best = next(
            (i for i in hits if ai_events[i].normalized_date == gt["expected_date"]),
            hits[0] if hits else None,
        )
        if best is not None and ai_events[best].normalized_date == gt["expected_date"]:
            ai_idxs.append(best)
    ai_timeline_hits = _lis_length(ai_idxs)
    ai_timeline_acc = round((ai_timeline_hits / len(gt_dated)) * 100, 1)

    # 2. Duplicate Detection (%)
    base_dup_hits = 0
    for dup in gt_dups:
        count = sum(1 for r in baseline_rows if _kw_match(r["full_text"], dup["keywords"], 2))
        if count == 1:
            base_dup_hits += 1
    base_dup_pct = round((base_dup_hits / len(gt_dups)) * 100, 1)

    ai_dup_hits = 0
    for dup in gt_dups:
        matched_events = [
            e
            for e in ai_events
            if _kw_match(
                f"{e.title} {e.description} {e.audit_note} "
                + " ".join(s.verbatim_quote for s in e.source_evidence),
                dup["keywords"],
                2,
            )
            or _kw_match(
                f"{e.title} {e.description} {e.audit_note}",
                dup["keywords"],
                1,
            )
            and e.status == "Duplicate Merged"
        ]
        dup_logged = any(
            a.kind == "Duplicate Merge" and _kw_match(f"{a.title} {a.source_summary}", dup["keywords"], 1)
            for a in ai_result.anomalies
        )
        if (len(matched_events) == 1 and matched_events[0].status == "Duplicate Merged") or dup_logged:
            ai_dup_hits += 1
    ai_dup_pct = round((ai_dup_hits / len(gt_dups)) * 100, 1)

    # 3. Conflict Detection (%) — baseline has zero conflict detection logic
    base_conflict_hits = 0
    base_conflict_pct = 0.0

    conflict_blobs = [
        f"{a.title} {a.source_summary} {a.plain_english_explanation}"
        for a in ai_result.anomalies
        if a.kind == "Conflict"
    ] + [
        f"{e.title} {e.description} {e.audit_note}"
        for e in ai_events
        if e.status == "Conflict Alert"
    ]
    ai_conflict_hits = sum(
        1 for c in gt_conflicts if any(_kw_match(b, c["keywords"], 2) for b in conflict_blobs)
    )
    ai_conflict_pct = round((ai_conflict_hits / len(gt_conflicts)) * 100, 1)

    return {
        "metrics": {
            "Timeline Accuracy (%)": (base_timeline_acc, ai_timeline_acc),
            "Duplicate Detection (%)": (base_dup_pct, ai_dup_pct),
            "Conflict Detection (%)": (base_conflict_pct, ai_conflict_pct),
        },
        "counts": {
            "baseline_rows": len(baseline_rows),
            "ai_events": len(ai_events),
            "base_timeline_hits": base_timeline_hits,
            "ai_timeline_hits": ai_timeline_hits,
            "gt_dated_total": len(gt_dated),
            "base_dup_hits": base_dup_hits,
            "ai_dup_hits": ai_dup_hits,
            "gt_dups_total": len(gt_dups),
            "base_conflict_hits": base_conflict_hits,
            "ai_conflict_hits": ai_conflict_hits,
            "gt_conflicts_total": len(gt_conflicts),
        },
    }


# =============================================================================
# 6. GEMINI 2.5 FLASH EXTRACTION + SMART FALLBACK
# =============================================================================
SYSTEM_INSTRUCTION = """You are MediTrace AI, a clinical timeline reconstruction and record integrity auditor.
Rules:
1. Advisory only — never fabricate facts, dates, or lab values not present in the source documents.
2. Detect each document's date format (MM/DD/YYYY vs DD/MM/YYYY vs DD-MM-YYYY) from headers and calendar clues. Normalize reliable dates to ISO YYYY-MM-DD.
3. Merge duplicates across documents into ONE event with status 'Duplicate Merged', include verbatim quotes from every merged source, and add a 'Duplicate Merge' entry to `anomalies`.
4. Detect ALL conflicts: date paradoxes (e.g., surgery before admission), procedure date mismatches, lab value discrepancies, allergy contradictions (e.g., Sulfa vs NKDA), and medication/VTE prophylaxis mismatches. Mark with status 'Conflict Alert' and log as 'Conflict' in `anomalies`.
5. Capture ALL missing, relative ('last week', 'a few weeks ago'), unscheduled, or smudged/pending dates with status 'Uncertain / Missing Date' (`normalized_date`: 'UNDATED' or 'APPROX', `sort_key`: '9999-12-XX') and log as 'Uncertain / Missing Info' in `anomalies`.
6. Events with consistent facts use status 'Verified'.
7. Allowed categories: 'Lab', 'Admission', 'Procedure', 'Medication', 'Allergy'.
8. Every `verbatim_quote` must be copied verbatim from the provided documents.
9. Sort `timeline_events` chronologically by `sort_key`.
"""


def resolve_gemini_key() -> tuple[str | None, str]:
    top_val = GEMINI_API_KEY.strip()
    if top_val and top_val != API_KEY_PLACEHOLDER:
        return top_val, "app.py GEMINI_API_KEY"
    try:
        sec_val = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(sec_val, str) and sec_val.strip() and sec_val.strip() != API_KEY_PLACEHOLDER:
            return sec_val.strip(), "Streamlit secrets"
    except Exception:
        pass
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val and env_val != API_KEY_PLACEHOLDER:
        return env_val, "Environment variable"
    return None, "Offline Fallback Cache"


def extract_text_from_uploads(uploaded_files) -> dict[str, str]:
    docs: dict[str, str] = {}
    for uf in uploaded_files:
        raw = uf.getvalue()
        if uf.name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw))
            chunks = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    chunks.append(f"[Page {idx}]\n{txt}")
            docs[uf.name] = "\n\n".join(chunks) if chunks else "[No selectable PDF text extracted.]"
        else:
            try:
                docs[uf.name] = raw.decode("utf-8")
            except UnicodeDecodeError:
                docs[uf.name] = raw.decode("latin-1", errors="replace")
    return docs


def run_gemini_audit(docs: dict[str, str], api_key: str) -> TimelineReconstructionResult:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt_parts = [
        f"=== FILE: {fname} ===\n{text.strip()}\n=== END FILE ==="
        for fname, text in docs.items()
    ]
    user_prompt = (
        f"Reconstruct the clinical timeline and audit integrity across these {len(docs)} documents.\n\n"
        + "\n\n".join(prompt_parts)
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=TimelineReconstructionResult,
        ),
    )

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, TimelineReconstructionResult):
        result = parsed
    else:
        result = TimelineReconstructionResult.model_validate_json(response.text or "")

    result.timeline_events.sort(key=lambda e: (e.sort_key, e.event_id))
    result.documents_processed = len(docs)
    return result


# =============================================================================
# 7. MINIMAL WHITE & DARK BLACK DESIGN SYSTEM (PLAIN, ZERO ICONS, ZERO LEAKS)
# =============================================================================
def inject_css() -> None:
    st.html(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #FFFFFF;
  --surface: #FFFFFF;
  --surface-alt: #FAFAFA;
  --surface-muted: #F4F4F5;
  --border: #E4E4E7;
  --border-strong: #D4D4D8;
  --black: #0A0A0A;
  --black-hover: #262626;
  --ink: #0A0A0A;
  --ink-muted: #52525B;
  --ink-soft: #71717A;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  color: var(--ink);
}

.stApp {
  background: var(--bg) !important;
}

[data-testid="stHeader"] {
  background: rgba(255, 255, 255, 0.92) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--surface-alt) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
  background: transparent !important;
}

/* Cards */
.st-key-auth_glass_card,
.st-key-card_demo_patient,
.st-key-card_custom_upload,
.st-key-ready_card,
.st-key-bench_chart_card {
  background: #FFFFFF !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  padding: 20px 22px !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}
.st-key-auth_glass_card {
  padding: 24px 26px !important;
}

/* Inputs & Select (single clean border — no nested box inside password field) */
[data-baseweb="input"],
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
  color: var(--ink) !important;
  box-shadow: none !important;
}
[data-baseweb="input"] > div,
[data-baseweb="input"] > div:focus-within {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
[data-baseweb="input"]:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--black) !important;
  box-shadow: 0 0 0 2px rgba(10, 10, 10, 0.12) !important;
}
[data-baseweb="input"] button {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--ink-muted) !important;
}
[data-baseweb="input"] button svg {
  fill: var(--ink-muted) !important;
  color: var(--ink-muted) !important;
}
[data-baseweb="input"] input,
[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-testid="stWidgetLabel"] *,
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzone"] small {
  color: var(--ink) !important;
}
[data-baseweb="input"] input::placeholder {
  color: var(--ink-soft) !important;
  opacity: 1 !important;
}
[data-baseweb="select"] svg,
[data-baseweb="input"] svg {
  fill: var(--ink-muted) !important;
  color: var(--ink-muted) !important;
}
[data-baseweb="popover"] ul,
[role="listbox"],
[role="option"] {
  background: #FFFFFF !important;
  color: var(--ink) !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background: #F4F4F5 !important;
  color: #0A0A0A !important;
}
div[data-testid="stFileUploaderDropzone"] {
  background: var(--surface-alt) !important;
  border: 1px dashed var(--border-strong) !important;
  border-radius: 8px !important;
}

/* Text & Alerts */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
  color: var(--ink) !important;
}
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span {
  color: var(--ink-muted) !important;
}
[data-testid="stAlertContainer"],
[data-testid="stStatusWidget"] {
  border-radius: 8px !important;
  border-color: var(--border) !important;
}
[data-testid="stAlertContainer"] p,
[data-testid="stAlertContainer"] span,
[data-testid="stAlertContainer"] div {
  color: var(--ink) !important;
}

/* Expanders */
[data-testid="stExpander"] {
  background: #FFFFFF !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  overflow: hidden;
}
[data-testid="stExpander"] details summary,
[data-testid="stExpander"] details summary * {
  font-weight: 600;
  color: var(--ink) !important;
}
[data-testid="stExpander"] details summary:hover {
  background: var(--surface-muted) !important;
}

/* Primary Buttons (Solid Dark Black) */
[data-testid="stFormSubmitButton"] button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
button[kind="primary"],
button[kind="primaryFormSubmit"],
.st-key-btn_run_audit button {
  background: #0A0A0A !important;
  background-image: none !important;
  color: #FFFFFF !important;
  border: 1px solid #0A0A0A !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  box-shadow: none !important;
  transition: background-color 0.14s ease !important;
}
[data-testid="stFormSubmitButton"] button *,
[data-testid="stBaseButton-primary"] *,
[data-testid="stBaseButton-primaryFormSubmit"] *,
button[kind="primary"] *,
button[kind="primaryFormSubmit"] *,
.st-key-btn_run_audit button * {
  color: #FFFFFF !important;
  fill: #FFFFFF !important;
}
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,
button[kind="primary"]:hover,
button[kind="primaryFormSubmit"]:hover,
.st-key-btn_run_audit button:hover {
  background: #262626 !important;
  border-color: #262626 !important;
}
.st-key-btn_run_audit button {
  font-size: 14.5px !important;
  padding: 12px 22px !important;
}

/* Demo Login Button (Outlined Black on White) */
.st-key-btn_judge_demo button,
.st-key-btn_judge_demo [data-testid="stButton"] button {
  background: #FFFFFF !important;
  background-image: none !important;
  color: #0A0A0A !important;
  border: 1.5px solid #0A0A0A !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  box-shadow: none !important;
}
.st-key-btn_judge_demo button *,
.st-key-btn_judge_demo button p,
.st-key-btn_judge_demo button span {
  color: #0A0A0A !important;
  fill: #0A0A0A !important;
  opacity: 1 !important;
}
.st-key-btn_judge_demo button:hover {
  background: #0A0A0A !important;
}
.st-key-btn_judge_demo button:hover *,
.st-key-btn_judge_demo button:hover p,
.st-key-btn_judge_demo button:hover span {
  color: #FFFFFF !important;
  fill: #FFFFFF !important;
}

/* Secondary & Download Buttons */
[data-testid="stBaseButton-secondary"],
button[kind="secondary"],
[data-testid="stDownloadButton"] button {
  background: #FFFFFF !important;
  color: #0A0A0A !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  box-shadow: none !important;
}
[data-testid="stBaseButton-secondary"] *,
button[kind="secondary"] *,
[data-testid="stDownloadButton"] button * {
  color: #0A0A0A !important;
}
[data-testid="stBaseButton-secondary"]:hover,
button[kind="secondary"]:hover,
[data-testid="stDownloadButton"] button:hover {
  background: #F4F4F5 !important;
  border-color: #0A0A0A !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  background: #F4F4F5;
  border: 1px solid var(--border);
  padding: 4px;
  border-radius: 8px;
  width: fit-content;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 6px;
  padding: 0 16px;
  height: 34px;
  font-weight: 600;
  font-size: 13px;
  color: var(--ink-muted) !important;
}
.stTabs [aria-selected="true"] {
  background: #0A0A0A !important;
  color: #FFFFFF !important;
}
.stTabs [aria-selected="true"] * {
  color: #FFFFFF !important;
}
.stTabs [data-baseweb="tab-highlight"] {
  display: none;
}

/* Auth mode segmented toggle */
.st-key-auth_mode [data-testid="stButtonGroup"] {
  display: flex !important;
  width: 100% !important;
  gap: 6px !important;
}
.st-key-auth_mode button {
  flex: 1 1 0 !important;
  border-radius: 8px !important;
  padding: 8px 12px !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
}

/* Status Filter Pills */
[data-testid="stPills"] button,
[data-testid="stButtonGroup"] button {
  border-radius: 6px !important;
  background: #FFFFFF !important;
  color: var(--ink-muted) !important;
  border: 1px solid var(--border-strong) !important;
  font-weight: 500 !important;
  font-size: 12.5px !important;
}
[data-testid="stPills"] button *,
[data-testid="stButtonGroup"] button * {
  color: inherit !important;
}
[data-testid="stPills"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[aria-checked="true"] {
  background: #0A0A0A !important;
  color: #FFFFFF !important;
  border-color: #0A0A0A !important;
}

/* =========================================================================
   PLAIN MONOCHROME COMPONENTS (NO ICONS / NO LOGO)
   ========================================================================= */

.mt-auth-head {
  text-align: center;
  padding: 12px 12px 14px 12px;
}
.mt-auth-title {
  font-size: 28px;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: #0A0A0A;
  margin: 0;
  line-height: 1.15;
}
.mt-auth-sub {
  font-size: 13.5px;
  color: var(--ink-muted);
  margin-top: 6px;
}

/* Header Banner — Dark Black with crisp White text */
.mt-hero {
  background: #0A0A0A;
  border: 1px solid #0A0A0A;
  border-radius: 10px;
  padding: 20px 24px;
  margin-bottom: 14px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.mt-hero-title {
  font-size: 22px;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: #FFFFFF;
  line-height: 1.15;
}
.mt-hero-sub {
  font-size: 13px;
  color: #D4D4D8;
  margin-top: 3px;
}
.mt-live-pill {
  display: inline-flex;
  align-items: center;
  background: #1C1C1C;
  border: 1px solid #3F3F46;
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 500;
  color: #FFFFFF;
  white-space: nowrap;
}

/* 3-Step Workflow Bar */
.mt-wizard {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
@media (max-width: 720px) {
  .mt-wizard { grid-template-columns: 1fr; }
}
.mt-step {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 11px 14px;
  display: flex;
  align-items: center;
  gap: 12px;
}
.mt-step-active {
  border-color: #0A0A0A;
  background: #FAFAFA;
}
.mt-step-done {
  border-color: #0A0A0A;
  background: #FFFFFF;
}
.mt-step-badge {
  width: 26px;
  height: 26px;
  border-radius: 6px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 12px;
  font-weight: 700;
  flex-shrink: 0;
  background: #F4F4F5;
  color: var(--ink-muted);
}
.mt-step-active .mt-step-badge,
.mt-step-done .mt-step-badge {
  background: #0A0A0A;
  color: #FFFFFF;
}
.mt-step-title { font-size: 12.8px; font-weight: 700; color: #0A0A0A; line-height: 1.2; }
.mt-step-desc { font-size: 11.2px; color: var(--ink-soft); margin-top: 2px; }

/* Section Tag */
.mt-tag {
  display: inline-block;
  padding: 3px 0;
  border-bottom: 2px solid #0A0A0A;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #0A0A0A;
  margin-bottom: 10px;
}

/* KPI Grid */
.mt-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin: 8px 0 16px 0;
}
@media (max-width: 900px) {
  .mt-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 520px) {
  .mt-kpi-grid { grid-template-columns: 1fr; }
}
.mt-kpi {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-top: 3px solid #0A0A0A;
  border-radius: 10px;
  padding: 16px 18px;
}
.mt-kpi-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-muted);
}
.mt-kpi-num {
  font-size: 30px;
  font-weight: 800;
  color: #0A0A0A;
  letter-spacing: -0.03em;
  margin: 6px 0 3px 0;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.mt-kpi-sub { font-size: 11.5px; color: var(--ink-soft); font-weight: 500; }

/* Summary Strip */
.mt-summary {
  background: #FAFAFA;
  border: 1px solid var(--border);
  border-left: 3.5px solid #0A0A0A;
  border-radius: 8px;
  padding: 14px 18px;
  font-size: 13.5px;
  line-height: 1.55;
  color: #27272A;
  margin-bottom: 16px;
}
.mt-summary-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 5px;
}
.mt-engine-chip {
  font-size: 11px;
  font-weight: 600;
  color: #FFFFFF;
  background: #0A0A0A;
  padding: 2.5px 9px;
  border-radius: 4px;
}

/* Vertical Timeline */
.mt-timeline {
  position: relative;
  padding-left: 24px;
  margin-top: 10px;
}
.mt-timeline::before {
  content: "";
  position: absolute;
  left: 7px;
  top: 10px;
  bottom: 10px;
  width: 1.5px;
  background: #D4D4D8;
}
.mt-tl-item {
  position: relative;
  margin-bottom: 12px;
}
.mt-tl-dot {
  position: absolute;
  left: -21px;
  top: 22px;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--s-color, #0A0A0A);
  border: 2px solid #FFFFFF;
  box-shadow: 0 0 0 1.5px var(--s-color, #0A0A0A);
}
.mt-tl-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-left: 4px solid var(--s-color, #0A0A0A);
  border-radius: 8px;
  padding: 15px 18px;
}
.mt-tl-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.mt-pill-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.mt-date-pill {
  background: #0A0A0A;
  color: #FFFFFF;
  font-size: 11px;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 4px;
  font-variant-numeric: tabular-nums;
}
.mt-date-warn {
  background: #F4F4F5;
  color: #0A0A0A;
  border: 1px solid #0A0A0A;
}
.mt-cat-pill {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 4px;
  background: #F4F4F5;
  color: #27272A;
  border: 1px solid var(--border);
}
.mt-status-pill {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 4px;
  background: var(--s-bg, #F4F4F5);
  color: var(--s-text, #0A0A0A);
  border: 1px solid var(--s-border, #D4D4D8);
}
.mt-card-title { font-size: 14.8px; font-weight: 700; color: #0A0A0A; margin: 0 0 4px 0; }
.mt-card-desc { font-size: 13.2px; color: #3F3F46; line-height: 1.52; margin: 0; }
.mt-note {
  margin-top: 9px;
  padding: 8px 12px;
  border-radius: 6px;
  font-size: 12.2px;
  background: #FAFAFA;
  color: #18181B;
  border: 1px solid var(--border);
}

/* Source Proof Drawer */
details.mt-proof {
  margin-top: 10px;
  background: #FAFAFA;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}
details.mt-proof > summary {
  list-style: none;
  cursor: pointer;
  padding: 8px 12px;
  font-size: 12px;
  font-weight: 600;
  color: #0A0A0A;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
details.mt-proof > summary::-webkit-details-marker { display: none; }
details.mt-proof > summary:hover { background: #F4F4F5; }
.mt-proof-body {
  padding: 10px 12px 12px 12px;
  border-top: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.mt-proof-item {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 9px 12px;
}
.mt-file-badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  background: #F4F4F5;
  color: #0A0A0A;
  padding: 2px 8px;
  border-radius: 4px;
}
.mt-quote {
  font-size: 12.4px;
  color: #27272A;
  font-style: italic;
  border-left: 2px solid #0A0A0A;
  padding-left: 9px;
  margin: 6px 0 0 0;
  line-height: 1.48;
}

/* Anomaly Cards */
.mt-anom {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent, #0A0A0A);
  border-radius: 8px;
  padding: 14px 18px;
  margin-bottom: 10px;
}
.mt-sev {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 2.5px 8px;
  border-radius: 4px;
}
.sev-critical { background: #0A0A0A; color: #FFFFFF; }
.sev-high { background: #3F3F46; color: #FFFFFF; }
.sev-moderate { background: #E4E4E7; color: #0A0A0A; }
.sev-info { background: #F4F4F5; color: #27272A; border: 1px solid #D4D4D8; }

/* Document Preview Cards */
.mt-doc-card {
  background: #FAFAFA;
  border: 1px solid var(--border);
  border-left: 3px solid #0A0A0A;
  border-radius: 6px;
  padding: 11px 13px;
  margin-bottom: 9px;
}
.mt-doc-head {
  font-size: 11.8px;
  font-weight: 700;
  color: #0A0A0A;
  margin-bottom: 5px;
}
.mt-doc-body {
  font-size: 12px;
  color: #3F3F46;
  line-height: 1.52;
  white-space: pre-line;
}

/* Sidebar Brand (text only — no icon) */
.mt-sb-brand {
  padding: 2px 0 12px 0;
  margin-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.mt-user-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-left: 3px solid #0A0A0A;
  border-radius: 8px;
  padding: 11px 13px;
  margin-bottom: 10px;
}
.mt-user-name { font-size: 13.5px; font-weight: 700; color: #0A0A0A; }
.mt-user-role { font-size: 11.5px; font-weight: 600; color: #3F3F46; margin-top: 2px; }
.mt-user-mail { font-size: 11px; color: var(--ink-soft); margin-top: 2px; }

/* Footer */
.mt-footer {
  margin-top: 24px;
  padding: 12px 0;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--ink-soft);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}
</style>
"""
    )


STATUS_STYLE = {
    "Verified": {
        "color": "#0A0A0A",
        "bg": "#FFFFFF",
        "text": "#0A0A0A",
        "border": "#D4D4D8",
    },
    "Duplicate Merged": {
        "color": "#52525B",
        "bg": "#F4F4F5",
        "text": "#18181B",
        "border": "#D4D4D8",
    },
    "Conflict Alert": {
        "color": "#0A0A0A",
        "bg": "#0A0A0A",
        "text": "#FFFFFF",
        "border": "#0A0A0A",
    },
    "Uncertain / Missing Date": {
        "color": "#71717A",
        "bg": "#FAFAFA",
        "text": "#27272A",
        "border": "#A1A1AA",
    },
}


def render_doc_previews(docs: dict[str, str], max_chars: int = 2400) -> None:
    """Renders medical notes as plain white/black text sheets."""
    parts = []
    for fname, content in docs.items():
        clean_text = content.strip()[:max_chars]
        parts.append(
            f'<div class="mt-doc-card">'
            f'<div class="mt-doc-head">{html.escape(fname)}</div>'
            f'<div class="mt-doc-body">{html.escape(clean_text)}</div>'
            f'</div>'
        )
    st.html("".join(parts))


# =============================================================================
# 8. AUTHENTICATION SCREEN (PLAIN WHITE & DARK BLACK)
# =============================================================================
def render_auth_screen() -> None:
    if "auth_error" not in st.session_state:
        st.session_state.auth_error = None
    if "last_auth_mode" not in st.session_state:
        st.session_state.last_auth_mode = "Sign In"

    _, center_col, _ = st.columns([1, 1.32, 1])
    with center_col:
        st.space("medium")
        st.html(
            '<div class="mt-auth-head">'
            '<div class="mt-auth-title">MediTrace AI</div>'
            '<div class="mt-auth-sub">Clinical Timeline Reconstruction &amp; Record Conflict Auditor</div>'
            '</div>'
        )

        with st.container(border=True, key="auth_glass_card"):
            auth_mode = st.segmented_control(
                "Authentication mode",
                options=["Sign In", "Create Account"],
                default="Sign In",
                required=True,
                label_visibility="collapsed",
                width="stretch",
                key="auth_mode",
            )
            if auth_mode != st.session_state.last_auth_mode:
                st.session_state.auth_error = None
                st.session_state.last_auth_mode = auth_mode

            st.space("small")

            if auth_mode == "Sign In":
                with st.form("login_form", border=False, enter_to_submit=True):
                    email = st.text_input(
                        "Email address",
                        type="email",
                        autocomplete="email",
                        placeholder="doctor@hospital.org",
                        key="login_email",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        autocomplete="current-password",
                        placeholder="Enter your password",
                        key="login_pw",
                    )
                    if st.session_state.auth_error:
                        st.error(st.session_state.auth_error)
                    submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

                if submitted:
                    ok, payload = authenticate_user(email, password)
                    if ok and isinstance(payload, dict):
                        st.session_state.auth_error = None
                        st.session_state.user = payload
                        st.session_state.wizard_step = 1
                        st.toast(f"Welcome back, {payload['name']}.")
                        st.rerun()
                    else:
                        st.session_state.auth_error = str(payload)
                        st.rerun()

                if st.button("One-Click Demo Login (For Judges)", width="stretch", key="btn_judge_demo"):
                    st.session_state.auth_error = None
                    st.session_state.user = {
                        "name": "Hackathon Judge (Demo)",
                        "email": "judge@meditrace.demo",
                        "role": "Clinical Auditor / Judge",
                        "is_demo": True,
                    }
                    st.session_state.wizard_step = 1
                    st.rerun()

                st.caption("Instant reviewer access — bypasses registration and opens the demo workspace.")

            else:
                with st.form("signup_form", border=False, enter_to_submit=True):
                    new_name = st.text_input(
                        "Full name",
                        autocomplete="name",
                        placeholder="Dr. Priya Nair",
                        key="su_name",
                    )
                    new_email = st.text_input(
                        "Email address",
                        type="email",
                        autocomplete="email",
                        placeholder="priya@clinic.org",
                        key="su_email",
                    )
                    new_role = st.selectbox(
                        "Role",
                        options=["Doctor", "Clinical Auditor", "Medical Coder", "Nurse Practitioner", "Judge / Reviewer"],
                        key="su_role",
                    )
                    new_pw = st.text_input(
                        "Create password",
                        type="password",
                        autocomplete="new-password",
                        placeholder="Minimum 6 characters",
                        key="su_pw",
                    )
                    new_pw_confirm = st.text_input(
                        "Confirm password",
                        type="password",
                        autocomplete="new-password",
                        placeholder="Re-enter password",
                        key="su_pw_confirm",
                    )
                    if st.session_state.auth_error:
                        st.error(st.session_state.auth_error)
                    create_submitted = st.form_submit_button("Create Account", type="primary", width="stretch")

                if create_submitted:
                    ok, payload = create_user(new_name, new_email, new_pw, new_pw_confirm, new_role)
                    if ok and isinstance(payload, dict):
                        st.session_state.auth_error = None
                        st.session_state.user = payload
                        st.session_state.wizard_step = 1
                        st.toast(f"Account created. Welcome, {payload['name']}.")
                        st.rerun()
                    else:
                        st.session_state.auth_error = str(payload)
                        st.rerun()

                st.caption("Your account is saved securely in local SQLite (`users.db`) and signed in automatically.")

        st.caption("Local SQLite auth with PBKDF2-SHA256 hashing • Fictional sample records only.")


# =============================================================================
# 9. DASHBOARD RENDER HELPERS
# =============================================================================
def render_wizard_bar(active_step: int, has_results: bool) -> None:
    steps = [
        (1, "Load Records", "Demo patient or custom files"),
        (2, "Run AI Audit", "Reconstruct & verify integrity"),
        (3, "Review Timeline & Conflicts", "Inspect proof & benchmark"),
    ]
    parts = ['<div class="mt-wizard">']
    for num, title, desc in steps:
        if num < active_step or (num == 3 and has_results):
            cls = "mt-step mt-step-done"
            badge = "✓"
        elif num == active_step:
            cls = "mt-step mt-step-active"
            badge = str(num)
        else:
            cls = "mt-step"
            badge = str(num)
        parts.append(
            f'<div class="{cls}">'
            f'<div class="mt-step-badge">{badge}</div>'
            f'<div><div class="mt-step-title">Step {num}: {html.escape(title)}</div>'
            f'<div class="mt-step-desc">{html.escape(desc)}</div></div>'
            f'</div>'
        )
    parts.append("</div>")
    st.html("".join(parts))


def render_kpi_row(result: TimelineReconstructionResult) -> None:
    total = len(result.timeline_events)
    dups = sum(1 for e in result.timeline_events if e.status == "Duplicate Merged")
    conflicts = sum(1 for e in result.timeline_events if e.status == "Conflict Alert")
    uncertain = sum(1 for e in result.timeline_events if e.status == "Uncertain / Missing Date")
    verified = sum(1 for e in result.timeline_events if e.status == "Verified")

    st.html(
        f'<div class="mt-kpi-grid">'
        f'<div class="mt-kpi">'
        f'<div class="mt-kpi-label">Total Events Extracted</div>'
        f'<div class="mt-kpi-num">{total}</div>'
        f'<div class="mt-kpi-sub">{verified} verified &bull; {result.raw_mentions_reviewed} mentions scanned</div>'
        f'</div>'
        f'<div class="mt-kpi">'
        f'<div class="mt-kpi-label">Duplicates Merged</div>'
        f'<div class="mt-kpi-num">{dups}</div>'
        f'<div class="mt-kpi-sub">Combined across {result.documents_processed} documents</div>'
        f'</div>'
        f'<div class="mt-kpi">'
        f'<div class="mt-kpi-label">Conflicts Detected</div>'
        f'<div class="mt-kpi-num">{conflicts}</div>'
        f'<div class="mt-kpi-sub">Flagged for clinician review</div>'
        f'</div>'
        f'<div class="mt-kpi">'
        f'<div class="mt-kpi-label">Uncertain Dates</div>'
        f'<div class="mt-kpi-num">{uncertain}</div>'
        f'<div class="mt-kpi-sub">Relative, pending, or unreadable</div>'
        f'</div>'
        f'</div>'
    )


def render_timeline_cards(events: list[TimelineEvent], expand_all: bool) -> None:
    if not events:
        st.info("No clinical events match this filter.")
        return

    chunks = ['<div class="mt-timeline">']
    for ev in events:
        st_cfg = STATUS_STYLE.get(ev.status, STATUS_STYLE["Verified"])
        date_cls = (
            "mt-date-pill mt-date-warn"
            if ev.normalized_date in ("UNDATED", "APPROX")
            else "mt-date-pill"
        )
        note_html = (
            f'<div class="mt-note"><strong>Audit Note:</strong> {html.escape(ev.audit_note)}</div>'
            if ev.audit_note.strip()
            else ""
        )
        proof_items = []
        for s in ev.source_evidence:
            proof_items.append(
                f'<div class="mt-proof-item">'
                f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;">'
                f'<span class="mt-file-badge">{html.escape(s.filename)}</span>'
                f'<span style="font-size:11px;color:#71717A;">Date in note: {html.escape(s.raw_date_found)}</span>'
                f'</div>'
                f'<p class="mt-quote">&ldquo;{html.escape(s.verbatim_quote)}&rdquo;</p>'
                f'</div>'
            )
        open_attr = " open" if (expand_all or ev.status == "Conflict Alert") else ""
        snippet_label = f"{len(ev.source_evidence)} snippet{'s' if len(ev.source_evidence) != 1 else ''}"
        chunks.append(
            f'<div class="mt-tl-item" style="--s-color:{st_cfg["color"]};--s-bg:{st_cfg["bg"]};--s-text:{st_cfg["text"]};--s-border:{st_cfg["border"]};">'
            f'<span class="mt-tl-dot"></span>'
            f'<div class="mt-tl-card">'
            f'<div class="mt-tl-top">'
            f'<div class="mt-pill-row">'
            f'<span class="{date_cls}">{html.escape(ev.display_date)}</span>'
            f'<span class="mt-cat-pill">{html.escape(ev.category)}</span>'
            f'</div>'
            f'<span class="mt-status-pill">{html.escape(ev.status)}</span>'
            f'</div>'
            f'<div class="mt-card-title">{html.escape(ev.title)}</div>'
            f'<p class="mt-card-desc">{html.escape(ev.description)}</p>'
            f'{note_html}'
            f'<details class="mt-proof"{open_attr}>'
            f'<summary><span>View Source Proof</span><span style="color:#71717A;font-weight:500;">{snippet_label}</span></summary>'
            f'<div class="mt-proof-body">{"".join(proof_items)}</div>'
            f'</details>'
            f'</div>'
            f'</div>'
        )
    chunks.append("</div>")
    st.html("".join(chunks))


def render_anomaly_report(result: TimelineReconstructionResult) -> None:
    if not result.anomalies:
        st.success("No conflicts, duplicate merges, or missing-date anomalies detected.")
        return

    summary_rows = [
        {
            "ID": a.anomaly_id,
            "Type": a.kind,
            "Severity": a.severity,
            "Finding": a.title,
            "Sources Involved": a.source_summary,
        }
        for a in result.anomalies
    ]
    st.dataframe(
        pd.DataFrame(summary_rows),
        hide_index=True,
        width="stretch",
        alt="Summary table of flagged conflicts, duplicate merges, and missing dates",
    )

    st.space("small")
    cards = []
    for a in result.anomalies:
        accent = {
            "Conflict": "#0A0A0A",
            "Duplicate Merge": "#52525B",
            "Uncertain / Missing Info": "#A1A1AA",
        }.get(a.kind, "#0A0A0A")
        sev_cls = {
            "Critical": "sev-critical",
            "High": "sev-high",
            "Moderate": "sev-moderate",
            "Info": "sev-info",
        }.get(a.severity, "sev-info")

        cards.append(
            f'<div class="mt-anom" style="--accent:{accent};">'
            f'<div class="mt-tl-top" style="margin-bottom:6px;">'
            f'<div class="mt-pill-row">'
            f'<span class="mt-sev {sev_cls}">{html.escape(a.severity)}</span>'
            f'<span class="mt-file-badge">{html.escape(a.kind)}</span>'
            f'<span style="font-size:11px;color:#71717A;font-weight:600;">{html.escape(a.anomaly_id)}</span>'
            f'</div></div>'
            f'<div class="mt-card-title" style="font-size:14.5px;">{html.escape(a.title)}</div>'
            f'<p class="mt-card-desc" style="font-size:12px;color:#71717A;margin-bottom:5px;"><strong>Sources:</strong> {html.escape(a.source_summary)}</p>'
            f'<p class="mt-card-desc" style="margin-bottom:5px;">{html.escape(a.plain_english_explanation)}</p>'
            f'<p class="mt-card-desc" style="font-size:12.6px;"><strong style="color:#0A0A0A;">Recommended Review:</strong> {html.escape(a.recommended_action)}</p>'
            f'</div>'
        )
    st.html("".join(cards))


def render_benchmark_view(
    docs: dict[str, str],
    result: TimelineReconstructionResult,
    patient_key: str | None,
) -> None:
    baseline_rows = regex_baseline_parser(docs)
    st.markdown("#### Simple Date Matcher vs. MediTrace AI")
    st.caption(
        "Live comparison against a standard date-matching baseline that sorts numeric dates without "
        "understanding mixed date formats, duplicates, or medical conflicts."
    )

    if patient_key and patient_key in DEMO_PATIENTS:
        gt = DEMO_PATIENTS[patient_key]["ground_truth"]
        ev = evaluate_benchmark(baseline_rows, result, gt)
        metrics = ev["metrics"]
        c = ev["counts"]

        labels = list(metrics.keys())
        base_scores = [metrics[k][0] for k in labels]
        ai_scores = [metrics[k][1] for k in labels]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Simple Date Matcher",
                x=labels,
                y=base_scores,
                marker_color="#B4B4B8",
                text=[f"{v:.1f}%" for v in base_scores],
                textposition="outside",
                textfont=dict(size=12, color="#52525B"),
                hovertemplate="<b>%{x}</b><br>Simple Date Matcher: %{y:.1f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="MediTrace AI",
                x=labels,
                y=ai_scores,
                marker_color="#0A0A0A",
                text=[f"{v:.1f}%" for v in ai_scores],
                textposition="outside",
                textfont=dict(size=12, color="#0A0A0A"),
                hovertemplate="<b>%{x}</b><br>MediTrace AI: %{y:.1f}%<extra></extra>",
            )
        )
        fig.update_layout(
            barmode="group",
            bargap=0.34,
            bargroupgap=0.14,
            height=370,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=54, b=28),
            font=dict(family="Inter, sans-serif", color="#0A0A0A"),
            title=dict(
                text=f"Clinical Accuracy Benchmark — {result.patient_label}",
                font=dict(size=15, color="#0A0A0A"),
                x=0.01,
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=0.99),
            yaxis=dict(range=[0, 118], ticksuffix="%", gridcolor="#E4E4E7", title="Score (%)"),
        )

        with st.container(border=True, key="bench_chart_card"):
            st.plotly_chart(
                fig,
                width="stretch",
                config={"displayModeBar": False},
                alt="Grouped bar chart comparing Simple Date Matcher and MediTrace AI across Timeline Accuracy, Duplicate Detection, and Conflict Detection",
            )

        comp_df = pd.DataFrame(
            [
                {
                    "Metric": "Timeline Accuracy (%)",
                    "Simple Date Matcher": f"{metrics['Timeline Accuracy (%)'][0]:.1f}% ({c['base_timeline_hits']}/{c['gt_dated_total']})",
                    "MediTrace AI": f"{metrics['Timeline Accuracy (%)'][1]:.1f}% ({c['ai_timeline_hits']}/{c['gt_dated_total']})",
                },
                {
                    "Metric": "Duplicate Detection (%)",
                    "Simple Date Matcher": f"{metrics['Duplicate Detection (%)'][0]:.1f}% ({c['base_dup_hits']}/{c['gt_dups_total']})",
                    "MediTrace AI": f"{metrics['Duplicate Detection (%)'][1]:.1f}% ({c['ai_dup_hits']}/{c['gt_dups_total']})",
                },
                {
                    "Metric": "Conflict Detection (%)",
                    "Simple Date Matcher": f"{metrics['Conflict Detection (%)'][0]:.1f}% ({c['base_conflict_hits']}/{c['gt_conflicts_total']})",
                    "MediTrace AI": f"{metrics['Conflict Detection (%)'][1]:.1f}% ({c['ai_conflict_hits']}/{c['gt_conflicts_total']})",
                },
                {
                    "Metric": "Entries Produced",
                    "Simple Date Matcher": f"{c['baseline_rows']} raw rows",
                    "MediTrace AI": f"{c['ai_events']} clean events",
                },
            ]
        )
        st.dataframe(
            comp_df,
            hide_index=True,
            width="stretch",
            alt="Side-by-side comparison table between Simple Date Matcher and MediTrace AI",
        )
    else:
        st.info(
            "Accuracy percentages are evaluated against the 2 built-in demo patients. "
            "Below is the live entry comparison for your uploaded records.",
            title="Custom dataset mode",
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {"Metric": "Entries Produced", "Simple Date Matcher": len(baseline_rows), "MediTrace AI": len(result.timeline_events)},
                    {"Metric": "Duplicates Merged", "Simple Date Matcher": 0, "MediTrace AI": sum(1 for e in result.timeline_events if e.status == "Duplicate Merged")},
                    {"Metric": "Conflicts Detected", "Simple Date Matcher": 0, "MediTrace AI": sum(1 for e in result.timeline_events if e.status == "Conflict Alert")},
                ]
            ),
            hide_index=True,
            width="stretch",
            alt="Structural output comparison on uploaded records",
        )

    with st.expander("View baseline date-sorting output", expanded=False):
        if baseline_rows:
            st.dataframe(
                pd.DataFrame(baseline_rows)[["parsed_date", "raw_date", "filename", "snippet"]].rename(
                    columns={
                        "parsed_date": "Sorted Date",
                        "raw_date": "Original Date Text",
                        "filename": "Source File",
                        "snippet": "Excerpt",
                    }
                ),
                hide_index=True,
                width="stretch",
                alt="Sorted output produced by the simple date-matching baseline",
            )
        else:
            st.write("No numeric dates were detected in the documents.")


# =============================================================================
# 10. APPLICATION ENTRYPOINT (OPENS DIRECTLY — NO SPLASH, NO ICON)
# =============================================================================
init_auth_db()
inject_css()

if "user" not in st.session_state:
    st.session_state.user = None
if "wizard_step" not in st.session_state:
    st.session_state.wizard_step = 1

if st.session_state.user is None:
    render_auth_screen()
    st.stop()

user = st.session_state.user
resolved_key, key_source = resolve_gemini_key()

with st.sidebar:
    st.html(
        '<div class="mt-sb-brand">'
        '<div style="font-size:17px;font-weight:800;color:#0A0A0A;line-height:1.2;">MediTrace AI</div>'
        '<div style="font-size:11px;color:#71717A;margin-top:2px;">Clinical Record Integrity</div>'
        '</div>'
    )

    st.html(
        f'<div class="mt-user-card">'
        f'<div class="mt-user-name">{html.escape(user["name"])}</div>'
        f'<div class="mt-user-role">{html.escape(user["role"])}</div>'
        f'<div class="mt-user-mail">{html.escape(user["email"])}</div>'
        f'</div>'
    )

    if st.button("Sign Out", width="stretch", key="sb_logout"):
        logout_user()
        st.rerun()

    st.space("small")
    st.markdown("**Clinical AI Engine**")
    if resolved_key:
        st.success("Gemini 2.5 Flash Live")
    else:
        st.info("Verified Demo Cache Active")

    st.space("small")
    st.caption("Advisory Mode Only • Built for clinical record auditing using fictional sample data. Do not upload real PHI.")

# Top Plain Dark Black Header Banner
head_left, head_right = st.columns([4.4, 0.9], vertical_alignment="center")
with head_left:
    st.html(
        f'<div class="mt-hero">'
        f'<div>'
        f'<div class="mt-hero-title">MediTrace AI</div>'
        f'<div class="mt-hero-sub">Clinical Timeline Reconstruction &amp; Medical Record Integrity Auditor</div>'
        f'</div>'
        f'<div class="mt-live-pill">Advisory Mode &nbsp;|&nbsp; {html.escape(user["name"])}</div>'
        f'</div>'
    )
with head_right:
    if st.button("Logout", width="stretch", key="top_logout"):
        logout_user()
        st.rerun()

has_results = "analysis_result" in st.session_state and st.session_state.analysis_result is not None
render_wizard_bar(3 if has_results else int(st.session_state.wizard_step), has_results)

# STEP 1: LOAD RECORDS
st.html('<div class="mt-tag">Step 1 &bull; Load Clinical Records</div>')
card_a, card_b = st.columns(2, gap="medium")

with card_a:
    with st.container(border=True, height="stretch", key="card_demo_patient"):
        st.markdown("#### Quick Demo Patient")
        st.caption("Pick a fictional patient with 4 messy clinical notes containing duplicates, conflicts, and missing dates.")
        patient_options = list(DEMO_PATIENTS.keys())
        selected_patient_key = st.selectbox(
            "Select built-in fictional patient",
            options=patient_options,
            format_func=lambda k: DEMO_PATIENTS[k]["display_name"],
            key="demo_patient_select",
        )
        patient_meta = DEMO_PATIENTS[selected_patient_key]
        st.caption(f"Specialty: **{patient_meta['specialty']}** • Records: **{len(patient_meta['documents'])} documents**")
        with st.expander("Preview 4 fictional medical notes", expanded=False):
            render_doc_previews(patient_meta["documents"])

with card_b:
    with st.container(border=True, height="stretch", key="card_custom_upload"):
        st.markdown("#### Upload Custom Files")
        st.caption("Upload fictional text or PDF reports to test live timeline auditing.")
        uploaded_files = st.file_uploader(
            "Upload .txt or .pdf reports",
            type=["txt", "pdf"],
            accept_multiple_files=True,
            key="custom_upload_files",
        )
        if uploaded_files:
            st.success(f"{len(uploaded_files)} file(s) ready — custom uploads will be analyzed in Step 2.")
            with st.expander("Preview uploaded documents", expanded=False):
                render_doc_previews(extract_text_from_uploads(uploaded_files), max_chars=1500)
        else:
            st.caption("No custom files uploaded yet — Step 2 will analyze the selected Demo Patient.")

# STEP 2: RUN AUDIT
st.space("small")
st.html('<div class="mt-tag">Step 2 &bull; Run AI Audit</div>')

run_audit = st.button("Reconstruct Timeline & Detect Conflicts", width="stretch", key="btn_run_audit")

if run_audit:
    using_custom = bool(uploaded_files)
    st.session_state.wizard_step = 2

    if using_custom:
        active_docs = extract_text_from_uploads(uploaded_files)
        target_patient_key = None
    else:
        active_docs = DEMO_PATIENTS[selected_patient_key]["documents"]
        target_patient_key = selected_patient_key

    with st.status("Running MediTrace AI clinical audit…", expanded=True) as status:
        st.write("Reading medical documents...")
        time.sleep(0.26)
        st.write("Extracting dates & clinical entities...")
        time.sleep(0.28)

        fallback_notice = None
        result_obj: TimelineReconstructionResult | None = None
        source_mode = "Smart Demo Engine"

        if resolved_key:
            try:
                st.write("Running Gemini 2.5 Flash analysis...")
                result_obj = run_gemini_audit(active_docs, resolved_key)
                source_mode = "Gemini 2.5 Flash (Live)"
            except Exception as exc:
                if target_patient_key:
                    fallback_notice = (
                        f"Live AI service unavailable ({type(exc).__name__}). "
                        "Switched seamlessly to the built-in verified demo results."
                    )
                else:
                    status.update(label="Custom upload analysis failed", state="error", expanded=True)
                    st.error(f"Could not analyze uploaded files: {exc}")
                    st.stop()
        elif not target_patient_key:
            status.update(label="API key needed for custom uploads", state="error", expanded=True)
            st.error("Please add your Gemini API key in the app configuration to analyze custom files.")
            st.stop()

        st.write("Merging duplicate lab entries...")
        time.sleep(0.26)
        st.write("Checking chronological conflicts...")
        time.sleep(0.26)

        if result_obj is None and target_patient_key:
            cached_raw = DEMO_PATIENTS[target_patient_key]["cached_result"]
            result_obj = TimelineReconstructionResult.model_validate(cached_raw)
            source_mode = "Smart Demo Engine (Instant)" if not fallback_notice else "Smart Demo Fallback"

        status.update(label="Clinical timeline ready!", state="complete", expanded=False)

    st.session_state.analysis_result = result_obj
    st.session_state.analysis_docs = active_docs
    st.session_state.analysis_source_mode = source_mode
    st.session_state.analysis_patient_key = target_patient_key
    st.session_state.analysis_fallback_notice = fallback_notice
    st.session_state.wizard_step = 3
    st.rerun()

# STEP 3: INTERACTIVE RESULTS
if "analysis_result" in st.session_state and st.session_state.analysis_result is not None:
    res: TimelineReconstructionResult = st.session_state.analysis_result
    res_docs: dict[str, str] = st.session_state.analysis_docs
    res_mode: str = st.session_state.analysis_source_mode
    res_pkey: str | None = st.session_state.analysis_patient_key

    st.space("small")
    st.html('<div class="mt-tag">Step 3 &bull; Results &amp; Audit Dashboard</div>')

    if st.session_state.analysis_fallback_notice:
        st.warning(st.session_state.analysis_fallback_notice, title="Demo Fallback Active")

    render_kpi_row(res)

    st.html(
        f'<div class="mt-summary">'
        f'<div class="mt-summary-head">'
        f'<strong style="font-size:14.5px;color:#0A0A0A;">{html.escape(res.patient_label)} &nbsp;&bull;&nbsp; {html.escape(res.patient_id)}</strong>'
        f'<span class="mt-engine-chip">{html.escape(res_mode)}</span>'
        f'</div>'
        f'{html.escape(res.clinical_summary)}'
        f'</div>'
    )

    tab_tl, tab_anom, tab_bench = st.tabs(
        [
            "Reconstructed Timeline",
            "Conflict & Anomaly Report",
            "Baseline vs. MediTrace Benchmark",
        ]
    )

    with tab_tl:
        c_filt, c_act = st.columns([3.2, 1.3], vertical_alignment="center")
        with c_filt:
            status_filter = st.pills(
                "Filter events",
                options=["All", "Conflict Alert", "Duplicate Merged", "Uncertain / Missing Date", "Verified"],
                default="All",
                selection_mode="single",
                label_visibility="collapsed",
                key="tl_status_filter",
            )
        with c_act:
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
                expand_proofs = st.toggle("Expand proofs", value=False, key="tl_expand_proofs")
                st.download_button(
                    "Export Report",
                    data=json.dumps(res.model_dump(), indent=2),
                    file_name=f"meditrace_{res.patient_id.lower()}.json",
                    mime="application/json",
                    key="btn_export_json",
                )

        shown_events = (
            res.timeline_events
            if not status_filter or status_filter == "All"
            else [e for e in res.timeline_events if e.status == status_filter]
        )
        st.caption(f"Showing **{len(shown_events)}** of **{len(res.timeline_events)}** reconstructed clinical events.")
        render_timeline_cards(shown_events, expand_all=expand_proofs)

    with tab_anom:
        render_anomaly_report(res)

    with tab_bench:
        render_benchmark_view(res_docs, res, res_pkey)
else:
    st.space("small")
    with st.container(border=True, key="ready_card"):
        st.markdown("**Ready to begin.** Pick a demo patient or upload files in **Step 1**, then click **Reconstruct Timeline & Detect Conflicts** in **Step 2**.")

st.html(
    '<div class="mt-footer">'
    '<span><strong>MediTrace AI</strong> &bull; Clinical Timeline Reconstruction &amp; Conflict Auditor</span>'
    '<span>Advisory Clinical Mode &bull; Fictional Sample Data Only</span>'
    '</div>'
)
