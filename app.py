"""Local Streamlit chat interface for the document Q&A project."""

from pathlib import Path
import importlib
import gc
import hashlib
import io
import json
import re
import os
import secrets
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone

import streamlit as st
from pypdf import PdfReader

import answer_pipeline as _answer_pipeline
_answer_pipeline = importlib.reload(_answer_pipeline)
HybridRetriever = _answer_pipeline.HybridRetriever
analyze_skill_gap = _answer_pipeline.analyze_skill_gap
create_chat_model = _answer_pipeline.create_chat_model
generate_answer = _answer_pipeline.generate_answer
load_vector_store = _answer_pipeline.load_vector_store

PROJECT_DIR = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_DIR / "docs"
ROLE_DATA_FILE = DOCS_DIR / "data_analyst_role.txt"
ROLE_CATALOG_FILE = PROJECT_DIR / "role_catalog.json"
SKILL_ALIASES_FILE = PROJECT_DIR / "skill_aliases.json"
SOURCE_METADATA_FILE = DOCS_DIR / "source_metadata.json"
APP_DATA_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".local" / "share"))) / "SkillGap"
ACCOUNT_DB_PATH = APP_DATA_DIR / "accounts.sqlite3"
FEEDBACK_PATH = APP_DATA_DIR / "feedback.jsonl"
INGESTION_STATUS_PATH = PROJECT_DIR / "db" / "ingestion_status.json"
INGESTION_HISTORY_PATH = PROJECT_DIR / "db" / "ingestion_history.jsonl"
INDEX_PATH = PROJECT_DIR / "db" / "chroma_ollama_v6"
ROLE_CATALOG = json.loads(ROLE_CATALOG_FILE.read_text(encoding="utf-8-sig"))
SKILL_ALIASES = json.loads(SKILL_ALIASES_FILE.read_text(encoding="utf-8")) if SKILL_ALIASES_FILE.exists() else {}
SKILL_ALIASES_BY_NAME = {name.casefold(): values for name, values in SKILL_ALIASES.items()}
INGESTION_SCRIPT = PROJECT_DIR / "ingestion_pipeline.py"
PIPELINE_REVISION = str(Path(_answer_pipeline.__file__).stat().st_mtime_ns)

st.set_page_config(page_title="Ask your documents", page_icon=":material/menu_book:", layout="centered")
st.title("Ask your documents")
st.caption("Search your text and PDF files by meaning and exact keywords, with answers grounded in their contents.")


@st.cache_resource
def get_components(pipeline_revision: str):
    vector_store = load_vector_store()
    return vector_store, create_chat_model(), HybridRetriever(vector_store)


def save_uploaded_files(uploaded_files) -> list[str]:
    """Save uploaded .txt and .pdf files under docs/ without overwriting existing files."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    saved_names = []

    for uploaded_file in uploaded_files:
        original_name = Path(uploaded_file.name).name
        original_path = Path(original_name)
        if original_path.suffix.lower() not in {".txt", ".pdf"} or not original_path.stem:
            raise ValueError(f"'{original_name}' must be a .txt or .pdf file.")

        contents = uploaded_file.getvalue()
        candidate = original_path.name
        destination = DOCS_DIR / candidate

        if destination.exists() and destination.read_bytes() == contents:
            saved_names.append(candidate)
            continue

        number = 2
        while destination.exists():
            candidate = f"{original_path.stem}_{number}{original_path.suffix}"
            destination = DOCS_DIR / candidate
            number += 1

        destination.write_bytes(contents)
        saved_names.append(candidate)

    return saved_names


def initialize_account_database() -> None:
    """Create local account and profile tables if they do not already exist."""
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS accounts ("
            "username TEXT PRIMARY KEY, salt BLOB NOT NULL, password_hash BLOB NOT NULL, created_at TEXT NOT NULL)"
        )
        account_columns = {row[1] for row in connection.execute("PRAGMA table_info(accounts)")}
        if "role" not in account_columns:
            connection.execute(
                "ALTER TABLE accounts ADD COLUMN role TEXT NOT NULL DEFAULT 'student'"
            )
        has_admin = connection.execute(
            "SELECT 1 FROM accounts WHERE role = 'admin' LIMIT 1"
        ).fetchone()
        if not has_admin:
            first_account = connection.execute(
                "SELECT username FROM accounts ORDER BY created_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
            if first_account:
                connection.execute(
                    "UPDATE accounts SET role = 'admin' WHERE username = ?", (first_account[0],)
                )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS profiles ("
            "username TEXT PRIMARY KEY REFERENCES accounts(username) ON DELETE CASCADE, "
            "profile_json TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600_000)


def create_local_account(username: str, password: str) -> tuple[bool, str]:
    username = username.strip().casefold()
    if not re.fullmatch(r"[a-z0-9_.-]{3,30}", username):
        return False, "Use a username with 3–30 letters, numbers, dots, dashes, or underscores."
    if len(password) < 10:
        return False, "Choose a password with at least 10 characters."
    salt = secrets.token_bytes(16)
    try:
        with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
            connection.execute(
                "INSERT INTO accounts (username, salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, salt, hash_password(password, salt), datetime.now(timezone.utc).isoformat()),
            )
    except sqlite3.IntegrityError:
        return False, "That username already exists on this computer."
    return True, username


def verify_local_account(username: str, password: str) -> str | None:
    username = username.strip().casefold()
    with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
        row = connection.execute(
            "SELECT salt, password_hash FROM accounts WHERE username = ?", (username,)
        ).fetchone()
    if row is None:
        return None
    candidate = hash_password(password, row[0])
    return username if secrets.compare_digest(candidate, row[1]) else None


def load_account_role(username: str) -> str:
    """Return the locally stored access role for a signed-in account."""
    with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
        row = connection.execute(
            "SELECT role FROM accounts WHERE username = ?", (username,)
        ).fetchone()
    return row[0] if row else "student"


def load_user_profile(username: str) -> dict:
    with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
        row = connection.execute(
            "SELECT profile_json FROM profiles WHERE username = ?", (username,)
        ).fetchone()
    return json.loads(row[0]) if row else {}


def save_user_profile(username: str, profile: dict) -> None:
    with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
        connection.execute(
            "INSERT INTO profiles (username, profile_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(username) DO UPDATE SET profile_json = excluded.profile_json, updated_at = excluded.updated_at",
            (username, json.dumps(profile, ensure_ascii=False), datetime.now(timezone.utc).isoformat()),
        )


def delete_user_profile(username: str) -> None:
    with sqlite3.connect(ACCOUNT_DB_PATH) as connection:
        connection.execute("DELETE FROM profiles WHERE username = ?", (username,))


def render_local_auth() -> None:
    """Render a local-only sign-in and account-creation gate."""
    st.header("Student sign in")
    st.caption(
        "Prototype accounts are stored under this Windows user account. Passwords are stored as salted hashes. "
        "This local prototype is not a production authentication service."
    )
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        with st.form("local_sign_in_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            account = verify_local_account(username, password)
            if account:
                st.session_state.auth_username = account
                st.rerun()
            else:
                st.error("Username or password was not recognized.")
    with register_tab:
        with st.form("local_register_form"):
            username = st.text_input("Choose a username", key="register_username")
            password = st.text_input("Choose a password", type="password", key="register_password")
            confirm = st.text_input("Confirm password", type="password", key="register_password_confirm")
            submitted = st.form_submit_button("Create local account", type="primary")
        if submitted:
            if password != confirm:
                st.error("The passwords do not match.")
            else:
                created, result = create_local_account(username, password)
                if created:
                    st.session_state.auth_username = result
                    st.rerun()
                else:
                    st.error(result)


def append_feedback(record: dict) -> None:
    """Append a small structured feedback record locally, without uploaded files."""
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_PATH.open("a", encoding="utf-8") as feedback_file:
        feedback_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_ingestion_status(result: subprocess.CompletedProcess) -> None:
    """Keep app-triggered runs in the same status record written by the pipeline."""
    INGESTION_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    status = {}
    if INGESTION_STATUS_PATH.exists():
        try:
            status = json.loads(INGESTION_STATUS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status = {}

    finished_at = datetime.now(timezone.utc).isoformat()
    output = result.stdout or ""
    page_match = re.search(r"Loaded (\d+) document page\(s\)", output)
    chunk_match = re.search(r"Stored (\d+) chunk\(s\)", output)
    status.update(
        {
            "trigger": "app",
            "status": "completed" if result.returncode == 0 else "failed",
            "success": result.returncode == 0,
            "return_code": result.returncode,
            "finished_at": finished_at,
            "run_at": finished_at,
            "source_files": sum(1 for pattern in ("*.txt", "*.pdf") for _ in DOCS_DIR.glob(pattern)),
            "message": "Index rebuild completed." if result.returncode == 0 else "Index rebuild failed.",
        }
    )
    if page_match:
        status["document_pages"] = int(page_match.group(1))
    if chunk_match:
        status["chunks"] = int(chunk_match.group(1))
    if result.returncode != 0:
        error = (result.stderr or status.get("error") or result.stdout or "No error details were returned.").strip()
        status["error"] = error[-4000:]
    else:
        status.pop("error", None)

    INGESTION_STATUS_PATH.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    with INGESTION_HISTORY_PATH.open("a", encoding="utf-8") as history_file:
        history_file.write(json.dumps(status, ensure_ascii=False) + "\n")


def load_ingestion_history() -> list[dict]:
    """Read saved rebuild attempts, skipping incomplete records safely."""
    if not INGESTION_HISTORY_PATH.exists():
        if INGESTION_STATUS_PATH.exists():
            try:
                latest = json.loads(INGESTION_STATUS_PATH.read_text(encoding="utf-8"))
                return [latest] if isinstance(latest, dict) else []
            except (OSError, json.JSONDecodeError):
                return []
        return []
    records = []
    try:
        lines = INGESTION_HISTORY_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            record = json.loads(line)
            if isinstance(record, dict):
                records.append(record)
        except json.JSONDecodeError:
            continue
    if not records and INGESTION_STATUS_PATH.exists():
        try:
            latest = json.loads(INGESTION_STATUS_PATH.read_text(encoding="utf-8"))
            if isinstance(latest, dict):
                records.append(latest)
        except (OSError, json.JSONDecodeError):
            pass
    return records

def load_feedback_records() -> list[dict]:
    """Read structured local feedback, ignoring incomplete lines safely."""
    if not FEEDBACK_PATH.exists():
        return []
    records = []
    for line in FEEDBACK_PATH.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def source_monitor_rows() -> list[dict]:
    """Combine document file details with optional source metadata tags."""
    if SOURCE_METADATA_FILE.exists():
        metadata = json.loads(SOURCE_METADATA_FILE.read_text(encoding="utf-8"))
    else:
        metadata = {}
    rows = []
    for path in sorted([*DOCS_DIR.glob("*.txt"), *DOCS_DIR.glob("*.pdf")]):
        tags = metadata.get(path.name, {})
        rows.append(
            {
                "File": path.name,
                "Type": tags.get("document_type", path.suffix.lstrip(".").lower()),
                "Role": tags.get("career_role", "general"),
                "Institution": tags.get("institution", "unknown"),
                "Source date": tags.get("source_date", "unknown"),
                "Version": tags.get("source_version", "unknown"),
                "Modified": datetime.fromtimestamp(path.stat().st_mtime).astimezone().strftime("%Y-%m-%d %H:%M"),
                "Size (KB)": round(path.stat().st_size / 1024, 1),
            }
        )
    return rows


def load_data_analyst_requirements() -> list[str]:
    """Load the starter role checklist from the indexed source file."""
    if not ROLE_DATA_FILE.exists():
        return ["SQL", "Excel", "Dashboarding", "Data analysis", "Communication"]
    for line in ROLE_DATA_FILE.read_text(encoding="utf-8").splitlines():
        if line.casefold().startswith("required skills:"):
            return [skill.strip().rstrip(".").strip() for skill in line.partition(":")[2].split(";") if skill.strip()]
    return []


def extract_uploaded_text(filename: str, contents: bytes) -> str:
    """Read text from an uploaded file without saving it to docs/."""
    if Path(filename).suffix.casefold() == ".pdf":
        reader = PdfReader(io.BytesIO(contents))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return contents.decode("utf-8-sig", errors="replace")


def find_catalog_skills(document_text: str, skill_catalog: list[str]) -> list[str]:
    """Find catalog terms explicitly present in text, without LLM guesses."""
    normalized_text = re.sub(r"[^a-z0-9]+", " ", document_text.casefold())
    found = []
    for skill in skill_catalog:
        phrases = SKILL_ALIASES_BY_NAME.get(skill.casefold(), [])
        if skill.casefold() != "r":
            phrases = [skill, *phrases]
        if any(
            re.search(
                rf"(?<![a-z0-9]){re.escape(re.sub(r'[^a-z0-9]+', ' ', phrase.casefold()).strip())}(?![a-z0-9])",
                normalized_text,
            )
            for phrase in phrases
        ):
            found.append(skill)
    return found


def classify_job_skills(job_text: str, skill_catalog: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Classify explicit skill mentions by nearby required/preferred section labels."""
    categories = {"required": [], "preferred": [], "other": []}
    evidence: dict[str, list[str]] = {}
    section = "other"
    segments = re.split(r"(?:\r?\n+|(?<=[.!?])\s+|;\s*)", job_text)
    preferred_heading = re.compile(r"\b(preferred|preferable|nice to have|bonus|desirable|desired|optional|a plus|advantageous|would be beneficial)\b", re.IGNORECASE)
    required_heading = re.compile(r"\b(required|requirements?|qualifications?|must have|minimum|essential|mandatory|you(?:'|’)ll need|what you(?:'|’)ll bring)\b", re.IGNORECASE)
    other_heading = re.compile(r"\b(responsibilities|what you(?:'|’)ll do|about us|about the role|job summary|benefits|duties|day.to.day|role overview)\b", re.IGNORECASE)

    for segment in segments:
        text = segment.strip().lstrip("•-* ").strip()
        if not text:
            continue
        if preferred_heading.search(text):
            section = "preferred"
        elif required_heading.search(text):
            section = "required"
        elif other_heading.search(text):
            section = "other"
        for skill in find_catalog_skills(text, skill_catalog):
            if skill not in categories[section]:
                categories[section].append(skill)
            snippet = f"{section.title()} section: {text}"
            if len(snippet) > 260:
                snippet = snippet[:257].rsplit(" ", 1)[0] + "..."
            evidence.setdefault(skill, [])
            if snippet not in evidence[skill]:
                evidence[skill].append(snippet)

    required_keys = {re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip() for s in categories["required"]}
    preferred_keys = {re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip() for s in categories["preferred"]}
    categories["preferred"] = [s for s in categories["preferred"] if re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip() not in required_keys]
    categories["other"] = [
        s for s in categories["other"]
        if re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip() not in required_keys | preferred_keys
    ]
    return categories, evidence


def rebuild_index() -> subprocess.CompletedProcess:
    """Rebuild Chroma from the current docs/ folder."""
    return subprocess.run(
        [sys.executable, str(INGESTION_SCRIPT), "--rebuild"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        check=False,
    )


try:
    initialize_account_database()
except OSError as error:
    st.error("Could not open local account storage.")
    st.code(str(error))
    st.stop()

if not st.session_state.get("auth_username"):
    render_local_auth()
    st.stop()

current_username = st.session_state.auth_username
current_role = load_account_role(current_username)
is_admin = current_role == "admin"
saved_profile = load_user_profile(current_username)


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    role_label = "administrator" if is_admin else "student"
    st.caption(f"Signed in locally as **{current_username}** ({role_label})")
    if st.button("Sign out", width="stretch"):
        for key in list(st.session_state):
            if key.startswith(("career_", "current_level_", "target_level_", "login_", "register_")):
                st.session_state.pop(key, None)
        st.session_state.pop("auth_username", None)
        st.session_state.pop("skill_gap_result", None)
        st.session_state.pop("skill_gap_sources", None)
        st.session_state.pop("skill_gap_signature", None)
        st.session_state.messages = []
        st.rerun()
    uploaded_files = None
    upload_and_rebuild = False
    rebuild_current = False
    if is_admin:
        st.write("Add `.txt` or `.pdf` files here, then rebuild the index to include them in search.")
        uploaded_files = st.file_uploader(
            "Choose documents",
            type=["txt", "pdf"],
            accept_multiple_files=True,
            help="Files are saved to this project's docs folder and processed on this computer.",
        )

        upload_and_rebuild = st.button(
            "Save uploads and rebuild index",
            disabled=not uploaded_files,
            type="primary",
            width="stretch",
        )
        rebuild_current = st.button("Rebuild from docs folder", width="stretch")

        existing_files = sorted((path.name for pattern in ("*.txt", "*.pdf") for path in DOCS_DIR.glob(pattern))) if DOCS_DIR.exists() else []
        st.caption(f"Documents in docs: {len(existing_files)}")
        for filename in existing_files:
            st.caption(f"- {filename}")
    else:
        st.caption("Source documents are managed by the administrator.")

    search_scope = st.selectbox(
        "Search scope",
        ["All documents", "Learning resources", "Data Analyst sources"],
        help="Filter search using the tags stored with indexed sources.",
    )

    st.divider()
    st.caption("Search and answer models run locally through Ollama.")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

if upload_and_rebuild or rebuild_current:
    try:
        if upload_and_rebuild:
            saved_names = save_uploaded_files(uploaded_files)
        else:
            saved_names = []

        with st.spinner("Rebuilding the document search index..."):
            # Release Chroma file handles before replacing its database on Windows.
            vector_store = None
            hybrid_retriever = None
            get_components.clear()
            gc.collect()
            result = rebuild_index()
            record_ingestion_status(result)

        if result.returncode != 0:
            st.error("Index rebuild failed. The existing index may need to be rebuilt again.")
            if result.stdout:
                with st.expander("Ingestion output"):
                    st.code(result.stdout)
            if result.stderr:
                st.code(result.stderr)
        else:
            st.session_state.messages = []
            st.session_state.index_notice = (
                f"Index rebuilt from {sum(1 for pattern in ('*.txt', '*.pdf') for _ in DOCS_DIR.glob(pattern))} document(s)."
            )
            get_components.clear()
            st.rerun()
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        record_ingestion_status(
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=str(error))
        )
        st.error("Could not save the files or rebuild the index.")
        with st.expander("Technical details"):
            st.code(str(error))

search_filters = {
    "All documents": None,
    "Learning resources": {"document_type": "learning_resource"},
    "Data Analyst sources": {"career_role": "data_analyst"},
}[search_scope]

if notice := st.session_state.pop("index_notice", None):
    st.success(notice)

try:
    vector_store, chat_model, hybrid_retriever = get_components(PIPELINE_REVISION)
except FileNotFoundError as error:
    st.error(str(error))
    st.info("Use the sidebar to add text files and build the index.")
    st.stop()
except Exception as error:
    st.error("Could not connect to Ollama. Make sure the Ollama app is running.")
    with st.expander("Technical details"):
        st.code(str(error))
    st.stop()

if is_admin:
    qa_tab, skill_gap_tab, source_monitor_tab = st.tabs(
        ["Document Q&A", "Career Skill Gap", "Admin: Source Monitor"]
    )
else:
    qa_tab, skill_gap_tab = st.tabs(["Document Q&A", "Career Skill Gap"])
    source_monitor_tab = st.empty()

with qa_tab:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.markdown("**Sources**")
                for source in message["sources"]:
                    st.caption(source)

    question = st.chat_input("Ask a question about your documents")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and writing an answer..."):
                try:
                    answer, sources = generate_answer(
                        vector_store, chat_model, question, hybrid_retriever, search_filters
                    )
                    st.markdown(answer)
                    if sources:
                        st.markdown("**Sources**")
                        for source in sources:
                            st.caption(source)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as error:
                    st.error("I couldn't complete that request. Check that Ollama is running.")
                    with st.expander("Technical details"):
                        st.code(str(error))

with skill_gap_tab:
    st.subheader("Compare your skills with a career role")
    st.write(
        "Upload a job description and resume. The app scans for known skill names, "
        "separates mentions under required and preferred headings, and lets you review the lists."
    )
    st.caption(
        "Uploaded job descriptions and resumes are used for this comparison only. They are not saved to docs or the search index. "
        "PDF files need selectable text; scanned-image PDFs are not read."
    )

    role_options = list(ROLE_CATALOG) + ["Custom role"]
    if "career_role_choice" not in st.session_state:
        saved_choice = saved_profile.get("role_choice")
        st.session_state.career_role_choice = saved_choice if saved_choice in role_options else role_options[0]
    role_choice = st.selectbox(
        "Career role (type to search)", role_options, key="career_role_choice"
    )
    role_definition = ROLE_CATALOG.get(role_choice, {})
    if role_definition:
        target_role = role_definition["target_role"]
        starter_skills = role_definition.get("required_skills", [])
        starter_preferred = role_definition.get("preferred_skills", [])
        st.caption(role_definition.get("source_note", "Starter checklist; review it against the actual job posting."))
        st.markdown(
            f"Role source: [{role_definition['source_name']}]({role_definition['source_url']}) "
            f"(accessed {role_definition['source_date']})."
        )
    else:
        if "career_custom_role" not in st.session_state:
            st.session_state.career_custom_role = saved_profile.get("target_role", "")
        target_role = st.text_input("Target role", placeholder="For example: Product Analyst", key="career_custom_role")
        starter_skills = []
        starter_preferred = []

    job_file = st.file_uploader("Upload job description (.txt or .pdf)", type=["txt", "pdf"], key="career_job_upload")
    alias_catalog = SKILL_ALIASES
    skill_catalog = list(dict.fromkeys(starter_skills + starter_preferred + list(alias_catalog)))
    detected_categories = {"required": [], "preferred": [], "other": []}
    job_evidence = {}
    defaults = {"required": starter_skills, "preferred": starter_preferred, "other": []}
    use_saved_profile = (
        bool(saved_profile)
        and job_file is None
        and saved_profile.get("role_choice") == role_choice
        and saved_profile.get("target_role", target_role).casefold() == target_role.casefold()
    )
    if use_saved_profile:
        defaults = {
            "required": saved_profile.get("required_skills", starter_skills),
            "preferred": saved_profile.get("preferred_skills", []),
            "other": saved_profile.get("other_skills", []),
        }
    if job_file is not None:
        try:
            job_text = extract_uploaded_text(job_file.name, job_file.getvalue())
            detected_categories, job_evidence = classify_job_skills(job_text, skill_catalog)
            defaults = detected_categories
            if any(detected_categories.values()):
                st.info(
                    "Check these lists before comparing. Unclear mentions appear under Other; "
                    "the scan may miss different wording."
                )
            else:
                st.warning("No known skill names were found. Add role requirements manually below.")
        except Exception as error:
            st.warning("Could not read that job description. You can enter requirements manually below.")
            with st.expander("Technical details"):
                st.code(str(error))

    if job_file is not None:
        signature = hashlib.sha256(job_file.getvalue() + role_choice.encode("utf-8")).hexdigest()[:16]
        prefix = f"career_job_requirements_{signature}"
    else:
        prefix = "career_manual_requirements"
    required_key, preferred_key, other_key = (f"{prefix}_{name}" for name in ("required", "preferred", "other"))
    for key, category in ((required_key, "required"), (preferred_key, "preferred"), (other_key, "other")):
        if key not in st.session_state:
            st.session_state[key] = ", ".join(defaults[category])

    st.text_area("Required skills (review and edit)", placeholder="SQL, Excel, Dashboarding", height=90, key=required_key)
    st.text_area("Preferred skills (review and edit)", placeholder="Python, Statistics", height=80, key=preferred_key)
    st.text_area(
        "Other skill mentions (move into Required or Preferred if appropriate)",
        placeholder="Mentions without a clear heading appear here.", height=70, key=other_key,
    )
    required_skills = [item.strip() for item in re.split(r"[,;\n]+", st.session_state[required_key]) if item.strip()]
    preferred_skills = [item.strip() for item in re.split(r"[,;\n]+", st.session_state[preferred_key]) if item.strip()]

    resume_file = st.file_uploader("Upload resume (.txt or .pdf)", type=["txt", "pdf"], key="career_resume_upload")
    detected_skills = []
    if resume_file is not None:
        resume_bytes = resume_file.getvalue()
        skills_signature = hashlib.sha256(resume_bytes + ",".join(required_skills + preferred_skills).encode("utf-8")).hexdigest()[:16]
        skills_key = f"career_resume_skills_{skills_signature}"
        try:
            resume_text = extract_uploaded_text(resume_file.name, resume_bytes)
            detected_skills = find_catalog_skills(resume_text, required_skills + preferred_skills)
            if detected_skills:
                st.caption("Skill names found in the resume: " + ", ".join(detected_skills))
            elif resume_text.strip():
                st.info("No listed role skills were found. You can enter skills manually below.")
            else:
                st.info("No selectable text was found. Use a text-based PDF or enter skills manually.")
        except Exception as error:
            st.warning("Could not read that resume. You can still enter skills manually below.")
            with st.expander("Technical details"):
                st.code(str(error))
    else:
        skills_key = "career_manual_skills"
    if skills_key not in st.session_state:
        saved_skills = saved_profile.get("student_skills", []) if use_saved_profile and resume_file is None else detected_skills
        st.session_state[skills_key] = ", ".join(saved_skills) if isinstance(saved_skills, list) else str(saved_skills)
    student_skills_text = st.text_area(
        "Your skills (review and edit the detected list)",
        placeholder="Detected skills appear here; you can add or remove items.", height=90, key=skills_key,
    )

    role_skills = list(dict.fromkeys(required_skills + preferred_skills))
    proficiency_signature = hashlib.sha256(",".join(role_skills).encode("utf-8")).hexdigest()[:12]
    skill_levels = {}
    if role_skills:
        with st.expander("Optional proficiency ratings"):
            st.caption(
                "Rate your current level and, if the posting says so, the level needed. "
                "Ratings are self-reported. Leave either field unset if you are unsure."
            )
            current_options = ["Not rated", "Beginner", "Intermediate", "Advanced"]
            target_options = ["Not specified", "Beginner", "Intermediate", "Advanced"]
            for skill in role_skills:
                skill_key = hashlib.sha256(skill.casefold().encode("utf-8")).hexdigest()[:10]
                st.markdown(f"**{skill}**")
                current_col, target_col = st.columns(2)
                current_key = f"current_level_{proficiency_signature}_{skill_key}"
                target_key = f"target_level_{proficiency_signature}_{skill_key}"
                saved_level = saved_profile.get("skill_levels", {}).get(skill, {}) if use_saved_profile else {}
                if current_key not in st.session_state:
                    st.session_state[current_key] = saved_level.get("current", "Not rated")
                if target_key not in st.session_state:
                    st.session_state[target_key] = saved_level.get("target", "Not specified")
                current_level = current_col.selectbox(
                    "Your level",
                    current_options,
                    key=current_key,
                )
                target_level = target_col.selectbox(
                    "Level needed for this role",
                    target_options,
                    key=target_key,
                )
                skill_levels[skill] = {"current": current_level, "target": target_level}

    with st.expander("Save or delete your student profile"):
        st.caption(
            "Profiles are stored in this Windows account's local app data. Only the role and skill lists/ratings are saved; "
            "uploaded resumes and job descriptions are not."
        )
        with st.form("save_student_profile_form"):
            profile_consent = st.checkbox(
                "I consent to save these role, skill, and proficiency values on this computer."
            )
            save_profile_clicked = st.form_submit_button("Save profile locally", type="primary")
        if save_profile_clicked:
            if not profile_consent:
                st.warning("Check the consent box before saving your profile.")
            else:
                profile_skills = [item.strip() for item in re.split(r"[,;\n]+", student_skills_text) if item.strip()]
                profile_data = {
                    "role_choice": role_choice,
                    "target_role": target_role.strip(),
                    "required_skills": required_skills,
                    "preferred_skills": preferred_skills,
                    "other_skills": [item.strip() for item in re.split(r"[,;\n]+", st.session_state[other_key]) if item.strip()],
                    "student_skills": profile_skills,
                    "skill_levels": skill_levels,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    save_user_profile(current_username, profile_data)
                    st.success("Your skill profile was saved on this computer.")
                except (OSError, sqlite3.Error) as error:
                    st.error("Could not save your profile.")
                    with st.expander("Technical details"):
                        st.code(str(error))

        if saved_profile:
            with st.form("delete_student_profile_form"):
                confirm_delete_profile = st.checkbox("I understand this permanently deletes my saved profile.")
                delete_profile_clicked = st.form_submit_button("Delete saved profile")
            if delete_profile_clicked:
                if not confirm_delete_profile:
                    st.warning("Confirm deletion before continuing.")
                else:
                    try:
                        delete_user_profile(current_username)
                        st.success("Saved profile deleted. Current form entries remain in this session until you sign out.")
                    except sqlite3.Error as error:
                        st.error("Could not delete the saved profile.")
                        with st.expander("Technical details"):
                            st.code(str(error))

    required_skills_text = st.session_state[required_key]
    preferred_skills_text = st.session_state[preferred_key]
    evidence_signature = repr(sorted((skill, tuple(snippets)) for skill, snippets in job_evidence.items()))
    levels_signature = repr(sorted((skill, row["current"], row["target"]) for skill, row in skill_levels.items()))
    comparison_signature = hashlib.sha256(
        f"{target_role}|{required_skills_text}|{preferred_skills_text}|{student_skills_text}|{evidence_signature}|{levels_signature}".encode("utf-8")
    ).hexdigest()
    if st.button("Compare skills", type="primary"):
        if not target_role.strip() or not student_skills_text.strip():
            st.warning("Enter a target role and at least one current skill.")
        elif not required_skills and not preferred_skills:
            st.warning("Enter or detect at least one required or preferred skill.")
        else:
            with st.spinner("Comparing skills and searching your documents..."):
                try:
                    result, sources = analyze_skill_gap(
                        vector_store, chat_model, target_role.strip(), student_skills_text.strip(),
                        ", ".join(required_skills), ", ".join(preferred_skills), job_evidence, skill_levels, hybrid_retriever, role_definition.get("role_key"),
                    )
                    st.session_state.skill_gap_result = result
                    st.session_state.skill_gap_sources = sources
                    st.session_state.skill_gap_signature = comparison_signature
                except Exception as error:
                    st.error("I couldn't complete the comparison. Check that Ollama is running.")
                    with st.expander("Technical details"):
                        st.code(str(error))

    if (
        st.session_state.get("skill_gap_result")
        and st.session_state.get("skill_gap_signature") == comparison_signature
    ):
        st.markdown(st.session_state.skill_gap_result)
        sources = st.session_state.get("skill_gap_sources", [])
        if sources:
            st.markdown("**Retrieved learning sources**")
            for source in sources:
                st.caption(source)

        report_sources = "\n".join(f"- {source}" for source in sources) or "- No source files were returned."
        report_text = (
            f"# Skill Gap Report\n\n"
            f"**Target role:** {target_role.strip()}\n\n"
            f"**Created:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n\n"
            f"## Comparison and learning recommendations\n\n"
            f"{st.session_state.skill_gap_result}\n\n"
            f"## Retrieved learning sources\n\n"
            f"{report_sources}\n"
        )
        safe_role_name = re.sub(r"[^a-z0-9]+", "_", target_role.casefold()).strip("_") or "career_role"
        st.download_button(
            "Download skill-gap report",
            data=report_text,
            file_name=f"skill_gap_report_{safe_role_name}.md",
            mime="text/markdown",
            key=f"download_skill_report_{comparison_signature}",
        )

        st.divider()
        st.subheader("Feedback and corrections")
        st.caption(
            "Feedback is saved only on this computer. Do not include names, contact details, or other personal information. "
            "Uploaded resumes and job postings are not stored."
        )
        feedback_skills = list(dict.fromkeys(required_skills + preferred_skills)) or ["General result"]
        with st.form("comparison_feedback_form", clear_on_submit=True):
            feedback_rating = st.radio(
                "Was this comparison accurate?",
                ["Yes", "Partly", "No"],
                horizontal=True,
            )
            feedback_skill = st.selectbox("Skill or result to correct", feedback_skills)
            feedback_issue = st.selectbox(
                "What needs attention?",
                [
                    "Skill was missed",
                    "Skill was matched incorrectly",
                    "Required/preferred category is wrong",
                    "Job-posting evidence is wrong",
                    "Learning resource is not relevant",
                    "Other",
                ],
            )
            feedback_comment = st.text_area(
                "Correction note (optional)",
                max_chars=500,
                placeholder="Briefly describe what should change.",
            )
            feedback_submitted = st.form_submit_button("Save feedback locally")
        if feedback_submitted:
            try:
                append_feedback(
                    {
                        "submitted_at": datetime.now(timezone.utc).isoformat(),
                        "target_role": target_role,
                        "rating": feedback_rating,
                        "skill": feedback_skill,
                        "issue": feedback_issue,
                        "correction_note": feedback_comment.strip(),
                    }
                )
                st.success("Feedback saved locally. It has not changed the skill catalog automatically.")
            except OSError as error:
                st.error("Could not save the feedback on this computer.")
                with st.expander("Technical details"):
                    st.code(str(error))


with source_monitor_tab:
    if not is_admin:
        st.error("Administrator access is required to view source monitoring and manage documents.")
        st.stop()
    st.subheader("Source and ingestion monitor")
    st.caption("Administrator view: source freshness, ingestion status, and local comparison feedback.")

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Source files", len(source_monitor_rows()))
    try:
        metric_col2.metric("Indexed chunks", vector_store._collection.count())
    except Exception:
        metric_col2.metric("Indexed chunks", "Unavailable")
    feedback_records = load_feedback_records()
    metric_col3.metric("Saved feedback", len(feedback_records))

    st.markdown("**Sources and freshness**")
    rows = source_monitor_rows()
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("No text or PDF source files are present in docs/.")

    st.markdown("**Last ingestion attempt**")
    if INGESTION_STATUS_PATH.exists():
        try:
            status = json.loads(INGESTION_STATUS_PATH.read_text(encoding="utf-8"))
            status_time = status.get("finished_at") or status.get("run_at") or status.get("started_at", "time unavailable")
            trigger = status.get("trigger", "unknown source")
            if status.get("success"):
                st.success(f"{status.get('message', 'Ingestion completed.')} ({trigger}) — {status_time}")
                details = []
                if status.get("source_files") is not None:
                    details.append(f"{status['source_files']} source files")
                if status.get("document_pages") is not None:
                    details.append(f"{status['document_pages']} document pages")
                if status.get("chunks") is not None:
                    details.append(f"{status['chunks']} indexed chunks")
                if details:
                    st.caption(" • ".join(details))
            elif status.get("status") == "running":
                st.info(f"Ingestion is running ({trigger}) — started {status.get('started_at', 'time unavailable')}")
            else:
                st.error(f"{status.get('message', 'Ingestion failed.')} ({trigger}) — {status_time}")
                if status.get("error"):
                    with st.expander("Ingestion error details"):
                        st.code(status["error"])
        except (OSError, json.JSONDecodeError) as error:
            st.warning(f"Could not read the last ingestion status: {error}")
    else:
        st.info("No ingestion run has been recorded yet.")
    st.markdown("**Recent ingestion attempts**")
    ingestion_history = load_ingestion_history()
    if ingestion_history:
        history_rows = [
            {
                "Finished": record.get("finished_at", record.get("started_at", "")),
                "Status": "Completed" if record.get("success") else "Failed",
                "Trigger": record.get("trigger", "unknown"),
                "Sources": record.get("source_files", 0),
                "Pages": record.get("document_pages", 0),
                "Chunks": record.get("chunks", 0),
                "Error": record.get("error", ""),
            }
            for record in ingestion_history[-10:][::-1]
        ]
        st.dataframe(history_rows, hide_index=True, width="stretch")
    else:
        st.info("No rebuild attempts have been saved yet.")
    st.markdown("**Recent feedback**")
    if feedback_records:
        recent_rows = [
            {
                "Submitted": record.get("submitted_at", ""),
                "Role": record.get("target_role", ""),
                "Rating": record.get("rating", ""),
                "Skill": record.get("skill", ""),
                "Issue": record.get("issue", ""),
            }
            for record in feedback_records[-10:][::-1]
        ]
        st.dataframe(recent_rows, hide_index=True, width="stretch")
    else:
        st.info("No comparison feedback has been saved yet.")





