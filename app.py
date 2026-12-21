import ast
import hmac
import html
import json
import pprint
import random
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4

import streamlit as st
from code_editor import code_editor
from google import genai
from pydantic import BaseModel, Field

from runner import (
    is_local_environment,
    make_grade_cache_key,
    run_tests,
    validate_problem_structure,
)

st.set_page_config(
    page_title="daily-leetcode",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_FILE = Path("assets/styles.css")
HISTORY_FILE = Path("history.json")
FIRESTORE_COLLECTION = "daily_leetcode_history"

DS_ML_TOPICS = [
    "Data Wrangling and Cleaning",
    "Feature Engineering and Preprocessing",
    "Statistics and Probability",
    "ML Evaluation Metrics",
    "ML Algorithms from Scratch",
    "Linear Algebra and Matrix Ops",
    "Time Series and Window Functions",
    "NLP and Text Processing",
]

GENERAL_TOPICS = [
    "Arrays and Hashing",
    "Two Pointers and Sliding Window",
    "Stacks, Queues, and Linked Lists",
    "Binary Search and Sorting",
    "Trees and Graphs",
    "Dynamic Programming and Greedy",
    "Python Engineering and Pipelines",
]

TOPICS_BY_FOCUS = {
    "Balanced (DS/ML + General)": DS_ML_TOPICS + GENERAL_TOPICS,
    "DS & ML Fundamentals": DS_ML_TOPICS,
    "General Coding & Algorithms": GENERAL_TOPICS,
}

FOCUS_GUIDANCE = {
    "Balanced (DS/ML + General)": (
        "Prioritize data science and machine learning contexts, while also "
        "including general algorithmic, data structure, or Python engineering "
        "problems that sharpen overall coding skill."
    ),
    "DS & ML Fundamentals": (
        "Focus directly on implementing core data science, statistics, "
        "evaluation metric, preprocessing, or ML mechanics from scratch."
    ),
    "General Coding & Algorithms": (
        "Focus on general Python problem-solving, data structures, and "
        "algorithms, optionally framed around realistic data or ML scenarios."
    ),
}


class TestCase(BaseModel):
    args_json: str = Field(
        description="Valid JSON array of positional arguments, e.g. '[[1.0, 2.0, 3.0], 2]'"
    )
    expected_json: str = Field(
        description="Valid JSON expected return value, e.g. '2.0'"
    )
    is_hidden: bool = Field(
        description="False for visible examples, True for hidden edge cases"
    )


class CodingProblem(BaseModel):
    title: str
    difficulty: Literal["Easy", "Medium", "Hard"]
    topic: str
    description: str
    constraints: list[str]
    function_name: str
    starter_code: str = Field(
        description="Multi-line PEP 8 Python function stub with newlines and 4-space indentation"
    )
    test_cases: list[TestCase]
    hints: list[str]
    solution_code: str = Field(
        description="Multi-line PEP 8 Python solution using newlines and 4-space indentation, no semicolons"
    )
    explanation: str


def inject_styles() -> None:
    if CSS_FILE.exists():
        st.html(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>")


def get_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def get_firebase_credentials() -> str:
    try:
        section = st.secrets.get("firebase")
        if section and "credentials_json" in section:
            return str(section["credentials_json"]).strip()
    except Exception:
        return ""
    return ""


@st.cache_resource
def get_firestore_client(credentials_json: str):
    from google.cloud import firestore
    from google.oauth2 import service_account

    info = json.loads(credentials_json)
    if isinstance(info.get("private_key"), str):
        info["private_key"] = info["private_key"].replace("\\n", "\n")
    creds = service_account.Credentials.from_service_account_info(info)
    return firestore.Client(credentials=creds, project=info.get("project_id"))


def safe_doc_id(raw_id: object) -> str:
    text = str(raw_id or "").strip().replace("/", "_")
    if not text or text in {".", ".."} or re.fullmatch(r"__.*__", text):
        return uuid4().hex[:8]
    return text[:200]


def sanitize_imported_history(raw_data) -> list[dict]:
    if not isinstance(raw_data, list):
        raise ValueError("History file must be a JSON array.")
    cleaned = []
    seen_ids = set()
    for item in raw_data:
        if not isinstance(item, dict) or "problem" not in item:
            continue
        try:
            problem = CodingProblem.model_validate(item["problem"])
        except Exception:
            continue
        entry_id = safe_doc_id(item.get("id"))
        if entry_id in seen_ids:
            entry_id = uuid4().hex[:8]
        seen_ids.add(entry_id)
        cleaned.append({
            "id": entry_id,
            "created_at": str(item.get("created_at") or ""),
            "passed": bool(item.get("passed", False)),
            "passed_at": item.get("passed_at"),
            "user_code": str(item.get("user_code") or problem.starter_code),
            "problem": problem.model_dump(),
        })
    return cleaned


def load_local_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        raw_data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return sanitize_imported_history(raw_data)
    except Exception:
        return []


def save_local_history(history: list[dict]) -> None:
    tmp_file = HISTORY_FILE.with_name(f"{HISTORY_FILE.stem}_{uuid4().hex[:6]}.tmp")
    tmp_file.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_file.replace(HISTORY_FILE)


def firestore_load_all(db) -> list[dict]:
    docs = db.collection(FIRESTORE_COLLECTION).stream()
    raw = []
    for doc in docs:
        data = doc.to_dict() or {}
        data.setdefault("id", doc.id)
        raw.append(data)
    cleaned = sanitize_imported_history(raw)
    cleaned.sort(key=lambda item: (item.get("created_at", ""), item.get("id", "")))
    return cleaned


def firestore_upsert(db, entry: dict) -> None:
    db.collection(FIRESTORE_COLLECTION).document(entry["id"]).set(entry)


def firestore_delete(db, entry_id: str) -> None:
    db.collection(FIRESTORE_COLLECTION).document(entry_id).delete()


def firestore_replace_all(db, history: list[dict]) -> None:
    col = db.collection(FIRESTORE_COLLECTION)
    existing_ids = {doc.id for doc in col.select([]).stream()}
    new_ids = {entry["id"] for entry in history}
    ops = [("delete", doc_id, None) for doc_id in (existing_ids - new_ids)]
    ops.extend(("set", entry["id"], entry) for entry in history)
    for start in range(0, len(ops), 400):
        batch = db.batch()
        for kind, doc_id, payload in ops[start : start + 400]:
            ref = col.document(doc_id)
            if kind == "delete":
                batch.delete(ref)
            else:
                batch.set(ref, payload)
        batch.commit()


def clear_active_problem() -> None:
    for key in ("problem", "current_id", "results", "editor_seed", "user_code"):
        st.session_state.pop(key, None)


def pick_random_topic(focus: str, last_topic: str | None = None) -> str:
    pool = TOPICS_BY_FOCUS[focus]
    candidates = [topic for topic in pool if topic != last_topic] or pool
    return random.choice(candidates)


def compute_streak(history: list[dict]) -> int:
    passed_dates = set()
    for entry in history:
        if entry.get("passed"):
            stamp = entry.get("passed_at") or entry.get("created_at", "")
            if len(stamp) >= 10:
                passed_dates.add(stamp[:10])
    if not passed_dates:
        return 0
    today = datetime.now().date()
    cursor = today if today.isoformat() in passed_dates else today - timedelta(days=1)
    streak = 0
    while cursor.isoformat() in passed_dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def activate_problem(entry: dict) -> None:
    problem = CodingProblem.model_validate(entry["problem"])
    code = entry.get("user_code") or problem.starter_code
    st.session_state["current_id"] = entry["id"]
    st.session_state["problem"] = problem
    st.session_state["editor_seed"] = code
    st.session_state["user_code"] = code
    st.session_state["editor_rev"] = st.session_state.get("editor_rev", 0) + 1
    st.session_state.pop("results", None)


def get_param_names(starter_code: str, function_name: str) -> list[str]:
    try:
        tree = ast.parse(starter_code)
    except SyntaxError:
        return []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return [arg.arg for arg in node.args.posonlyargs + node.args.args]
    return []


def is_scalar(value) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def format_value(value) -> str:
    if is_scalar(value):
        return repr(value)
    if (
        isinstance(value, list)
        and value
        and all(
            isinstance(row, list) and row and all(is_scalar(cell) for cell in row)
            for row in value
        )
    ):
        row_len = len(value[0])
        if all(len(row) == row_len for row in value):
            col_widths = [
                max(len(repr(row[col])) for row in value)
                for col in range(row_len)
            ]
            lines = []
            for row in value:
                cells = [
                    repr(cell).ljust(col_widths[col])
                    if isinstance(cell, str)
                    else repr(cell).rjust(col_widths[col])
                    for col, cell in enumerate(row)
                ]
                lines.append(f"    [{', '.join(cells)}],")
            return "[\n" + "\n".join(lines) + "\n]"
        lines = [f"    [{', '.join(repr(cell) for cell in row)}]," for row in value]
        return "[\n" + "\n".join(lines) + "\n]"
    single_line = repr(value)
    if len(single_line) <= 68:
        return single_line
    return pprint.pformat(value, indent=2, width=68, sort_dicts=False)


def format_args(args_json: str, param_names: list[str] | None = None) -> str:
    try:
        args = json.loads(args_json)
    except json.JSONDecodeError:
        return args_json
    if not isinstance(args, list):
        return format_value(args)
    use_names = bool(param_names) and len(param_names) == len(args)
    blocks = [
        f"{param_names[idx]} = {format_value(arg)}" if use_names else format_value(arg)
        for idx, arg in enumerate(args)
    ]
    return "\n\n".join(blocks)


def format_json_value(raw_json: str) -> str:
    try:
        return format_value(json.loads(raw_json))
    except json.JSONDecodeError:
        return raw_json


def generate_problem(
    difficulty: str,
    focus: str,
    topic: str,
    avoid_titles: list[str],
    api_key: str,
    max_attempts: int = 2,
) -> CodingProblem:
    if not api_key:
        raise ValueError("Enter your Gemini API key in the sidebar first.")

    client = genai.Client(api_key=api_key)
    avoid_line = (
        f"Avoid duplicating these recent problem titles: {', '.join(avoid_titles)}\n"
        if avoid_titles
        else ""
    )

    last_error = None
    for _ in range(max_attempts):
        try:
            interaction = client.interactions.create(
                model="gemini-helium",
                system_instruction=(
                    "You are a senior machine learning and software engineer designing "
                    "practical LeetCode-style Python coding problems. "
                    "Use Python standard library only (no numpy, pandas, scipy, or sklearn). "
                    "All function inputs and return values must be JSON-serializable "
                    "(int, float, str, bool, list, dict, or None). "
                    "For problems returning floats (directly or inside lists/dicts), "
                    "explicitly state rounding to 4 decimal places in the description and "
                    "apply round(..., 4) in solution_code and expected_json. "
                    "Double-check that solution_code matches every expected_json exactly. "
                    "Write unambiguous, self-contained problems with accurate test cases."
                ),
                input=(
                    f"Difficulty: {difficulty}\n"
                    f"Topic: {topic}\n"
                    f"Focus: {FOCUS_GUIDANCE[focus]}\n"
                    f"{avoid_line}"
                    "Include 2 visible example test cases and 3 hidden edge-case test cases. "
                    "Make sure solution_code passes every test case."
                ),
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": CodingProblem.model_json_schema(),
                },
            )
            problem = CodingProblem.model_validate_json(interaction.output_text)
            if validate_problem_structure(problem):
                return problem
            last_error = "Generated problem had invalid syntax or JSON test cases."
        except Exception as exc:
            last_error = str(exc)

    raise RuntimeError(last_error or "Generated problem failed validation. Try again.")


inject_styles()

server_api_key = get_secret("GEMINI_API_KEY")
app_password = get_secret("APP_PASSWORD")
firebase_creds = get_firebase_credentials()
has_passphrase = bool(app_password and server_api_key)
is_owner = False
db = None
storage_error = None

with st.sidebar:
    st.html('<p class="wordmark">daily-leetcode</p>')
    stats_slot = st.empty()

    st.html('<p class="section-label">API Key</p>')
    if server_api_key and not app_password:
        st.session_state["api_key"] = server_api_key
        is_owner = True
        st.caption("Using local secrets.toml")
    else:
        entered = st.text_input(
            "Passphrase or API Key" if has_passphrase else "Gemini API Key",
            type="password",
            placeholder="Passphrase or API key" if has_passphrase else "Paste your Gemini API key",
            label_visibility="collapsed",
            key="api_key_input",
        ).strip()
        if entered:
            if has_passphrase and hmac.compare_digest(
                entered.encode("utf-8"), app_password.encode("utf-8")
            ):
                st.session_state["api_key"] = server_api_key
                is_owner = True
            else:
                st.session_state["api_key"] = entered
        else:
            st.session_state.pop("api_key", None)

    if is_owner and firebase_creds:
        try:
            db = get_firestore_client(firebase_creds)
            storage_mode = "firestore"
            st.caption("Unlocked owner key (Firestore).")
        except Exception as exc:
            storage_mode = "session"
            storage_error = f"Firestore connection failed: {exc}"
            st.caption("Unlocked owner key (Firestore error).")
    elif is_owner:
        storage_mode = "file"
        if app_password:
            st.caption("Unlocked owner key (history.json).")
    else:
        storage_mode = "session"

    prev_mode = st.session_state.get("storage_mode", "session")
    if prev_mode != storage_mode:
        st.session_state["storage_mode"] = storage_mode
        clear_active_problem()
        st.session_state.pop("history_loaded", None)
        if storage_mode == "session":
            st.session_state["history"] = []

    if storage_mode == "firestore":
        if not st.session_state.get("history_loaded"):
            try:
                st.session_state["history"] = firestore_load_all(db)
                st.session_state["history_loaded"] = True
            except Exception as exc:
                st.session_state["history"] = []
                storage_error = f"Failed to load history from Firestore: {exc}"
        history = st.session_state.get("history", [])
    elif storage_mode == "file":
        if not st.session_state.get("history_loaded"):
            st.session_state["history"] = load_local_history()
            st.session_state["history_loaded"] = True
        history = st.session_state.get("history", [])
    else:
        history = st.session_state.setdefault("history", [])

    total_count = len(history)
    solved_count = sum(1 for entry in history if entry.get("passed"))
    streak_days = compute_streak(history)
    stats_line = f"{solved_count}/{total_count} solved"
    if streak_days > 0:
        stats_line = f"{stats_line} · {streak_days}d streak"
    stats_slot.html(f'<p class="quiet-meta">{stats_line}</p>')

    if "problem" not in st.session_state and history:
        activate_problem(history[-1])

    st.divider()
    st.html('<p class="section-label">New Problem</p>')
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=0)
    focus = st.selectbox("Focus", list(TOPICS_BY_FOCUS.keys()), index=0)
    generate_clicked = st.button(
        "Generate",
        type="primary",
        width="stretch",
    )

    st.divider()
    if storage_mode == "firestore":
        hist_head, sync_col = st.columns([0.78, 0.22])
        with hist_head:
            st.html('<p class="section-label">History</p>')
        with sync_col:
            if st.button(
                "",
                key="sync_history",
                icon=":material/sync:",
                type="tertiary",
                help="Sync from Firestore",
            ):
                st.session_state.pop("history_loaded", None)
                clear_active_problem()
                st.rerun()
    else:
        st.html('<p class="section-label">History</p>')

    history_filter = (
        st.segmented_control(
            "Filter history",
            ["All", "Passed", "Unsolved"],
            default="All",
            label_visibility="collapsed",
            width="stretch",
        )
        or "All"
    )
    search_query = st.text_input(
        "Search",
        placeholder="Filter by title or topic",
        label_visibility="collapsed",
    ).strip().lower()

    if history_filter == "Passed":
        filtered = [entry for entry in history if entry.get("passed")]
    elif history_filter == "Unsolved":
        filtered = [entry for entry in history if not entry.get("passed")]
    else:
        filtered = history

    if search_query:
        filtered = [
            entry
            for entry in filtered
            if search_query in entry["problem"]["title"].lower()
            or search_query in entry["problem"]["topic"].lower()
        ]

    current_id = st.session_state.get("current_id")
    with st.container(height=280, border=False, key="history-list"):
        if not filtered:
            st.caption("No problems yet.")
        for entry in reversed(filtered):
            is_active = entry["id"] == current_id
            marker = "[x]" if entry.get("passed") else "[ ]"
            title = entry["problem"]["title"]
            short_title = title if len(title) <= 26 else title[:23] + "..."
            btn_type = "secondary" if is_active else "tertiary"
            if st.button(
                f"{marker} {short_title}",
                key=f"hist_{entry['id']}",
                type=btn_type,
                help=f"{title} — {entry['problem']['difficulty']}, {entry['problem']['topic']} ({entry['created_at']})",
                width="stretch",
            ):
                activate_problem(entry)
                st.rerun()

    st.download_button(
        "Export JSON",
        data=json.dumps(history, indent=2, ensure_ascii=False),
        file_name="history.json",
        mime="application/json",
        width="stretch",
    )
    uploaded = st.file_uploader(
        "Import history",
        type="json",
        label_visibility="collapsed",
    )
    if uploaded is not None and uploaded.file_id != st.session_state.get("last_import_id"):
        st.session_state["last_import_id"] = uploaded.file_id
        try:
            imported = sanitize_imported_history(json.loads(uploaded.getvalue().decode("utf-8")))
            if storage_mode == "firestore":
                firestore_replace_all(db, imported)
            elif storage_mode == "file":
                save_local_history(imported)
            st.session_state["history"] = imported
            st.session_state["history_loaded"] = True
            clear_active_problem()
            st.rerun()
        except Exception as exc:
            st.error(f"Invalid history file: {exc}")

    st.divider()
    st.caption("Theme: open ⋮ menu → Settings → Theme (Light / Dark / System).")

if storage_error:
    st.error(storage_error)

flash_error = st.session_state.pop("storage_flash_error", None)
if flash_error:
    st.error(flash_error)

active_api_key = st.session_state.get("api_key", "")
missing_key_msg = (
    "Enter the passphrase or your Gemini API key in the sidebar first."
    if has_passphrase
    else "Enter your Gemini API key in the sidebar first."
)

if generate_clicked:
    if not active_api_key:
        st.error(missing_key_msg)
    else:
        last_topic = history[-1]["problem"]["topic"] if history else None
        recent_titles = [entry["problem"]["title"] for entry in history[-15:]]
        chosen_topic = pick_random_topic(focus, last_topic)
        try:
            with st.spinner(f"Generating ({chosen_topic})..."):
                new_problem = generate_problem(
                    difficulty,
                    focus,
                    chosen_topic,
                    recent_titles,
                    active_api_key,
                )
            new_entry = {
                "id": uuid4().hex[:8],
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "passed": False,
                "passed_at": None,
                "user_code": new_problem.starter_code,
                "problem": new_problem.model_dump(),
            }
            if storage_mode == "firestore":
                firestore_upsert(db, new_entry)
            history.append(new_entry)
            if storage_mode == "file":
                save_local_history(history)
            st.session_state["history"] = history
            activate_problem(new_entry)
            st.rerun()
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

if "problem" not in st.session_state:
    if server_api_key and not app_password:
        st.markdown(
            "Click **Generate** in the sidebar to start — or import a saved `history.json`."
        )
    elif has_passphrase:
        st.markdown(
            "Enter the **passphrase** or your **Gemini API key** in the sidebar "
            "(stored only in this browser session), then click **Generate** — or import a saved `history.json`."
        )
    else:
        st.markdown(
            "Enter your **Gemini API key** in the sidebar (stored only in this browser session), "
            "then click **Generate** — or import a saved `history.json`."
        )
    st.stop()

problem = st.session_state["problem"]
current_id = st.session_state.get("current_id")
current_entry = next((entry for entry in history if entry["id"] == current_id), None)
status_text = "Passed" if current_entry and current_entry.get("passed") else "Unsolved"
param_names = get_param_names(problem.starter_code, problem.function_name)

left_col, right_col = st.columns([0.98, 1.22], gap="large")

with left_col:
    head_title, head_delete = st.columns([0.9, 0.1])
    with head_title:
        st.html(
            f'<p class="problem-title">{html.escape(problem.title)}</p>'
            f'<p class="problem-meta">{html.escape(problem.difficulty)} · {html.escape(problem.topic)} · {status_text}</p>'
        )
    with head_delete:
        if current_entry is not None and st.button(
            "",
            key="delete_current",
            icon=":material/delete:",
            type="tertiary",
            help="Delete from history",
        ):
            try:
                if storage_mode == "firestore":
                    firestore_delete(db, current_id)
                history = [entry for entry in history if entry["id"] != current_id]
                if storage_mode == "file":
                    save_local_history(history)
                st.session_state["history"] = history
                clear_active_problem()
                st.rerun()
            except Exception as exc:
                st.error(f"Delete failed: {exc}")

    tab_desc, tab_hints, tab_sol = st.tabs(["Description", "Hints", "Solution"])

    with tab_desc:
        st.markdown(problem.description)
        st.divider()
        st.markdown("**Examples**")
        example_num = 1
        for case in problem.test_cases:
            if case.is_hidden:
                continue
            with st.container(border=True):
                st.html(f'<p class="example-title">Example {example_num}</p>')
                st.html('<p class="field-label">Input</p>')
                st.code(
                    format_args(case.args_json, param_names),
                    language="python",
                    wrap_lines=False,
                )
                st.html('<p class="field-label">Output</p>')
                st.code(
                    format_json_value(case.expected_json),
                    language="python",
                    wrap_lines=False,
                )
            example_num += 1

        st.divider()
        st.markdown("**Constraints**")
        for item in problem.constraints:
            st.markdown(f"- {item}")

    with tab_hints:
        for idx, hint in enumerate(problem.hints, start=1):
            with st.expander(f"Hint {idx}"):
                st.markdown(hint)

    with tab_sol:
        with st.expander("Show reference solution"):
            st.code(problem.solution_code, language="python", line_numbers=True, wrap_lines=True)
            st.markdown(problem.explanation)

is_local = is_local_environment()
can_run_tests = is_local or is_owner

with right_col:
    bar_file, bar_run, bar_reset = st.columns([0.58, 0.24, 0.18])
    with bar_file:
        st.html('<div class="file-label">solution.py</div>')
    with bar_run:
        run_clicked = st.button(
            "Run Tests",
            type="primary",
            width="stretch",
            disabled=not can_run_tests,
        )
    with bar_reset:
        reset_clicked = st.button("Reset", width="stretch")

    if not can_run_tests:
        st.caption(
            "Run Tests is owner-only on the hosted app. Clone the repo and run locally to execute test cases."
        )

    if reset_clicked:
        st.session_state["editor_seed"] = problem.starter_code
        st.session_state["user_code"] = problem.starter_code
        st.session_state["editor_rev"] = st.session_state.get("editor_rev", 0) + 1
        st.session_state.pop("results", None)
        st.rerun()

    editor_key = f"editor_{current_id}_{st.session_state.get('editor_rev', 0)}"
    response = code_editor(
        st.session_state.get("editor_seed", problem.starter_code),
        lang="python",
        theme="default",
        height=[19, 30],
        shortcuts="vscode",
        response_mode=["debounce", "blur"],
        allow_reset=True,
        options={
            "wrap": True,
            "showLineNumbers": True,
            "fontSize": 13,
            "fontFamily": "'IBM Plex Mono', monospace",
            "tabSize": 4,
            "highlightActiveLine": True,
            "showPrintMargin": False,
        },
        key=editor_key,
    )

    last_id_key = f"last_resp_{editor_key}"
    if (
        response
        and response.get("id")
        and response["id"] != st.session_state.get(last_id_key)
    ):
        st.session_state[last_id_key] = response["id"]
        st.session_state["user_code"] = response.get("text", "")

    if run_clicked:
        if not can_run_tests:
            st.error("Run Tests is owner-only on the hosted app.")
        elif not active_api_key:
            st.error(missing_key_msg)
        else:
            active_code = st.session_state.get("user_code", problem.starter_code)
            cases_payload = [case.model_dump() for case in problem.test_cases]
            cache_key = make_grade_cache_key(active_code, problem.function_name, cases_payload)
            cache = st.session_state.setdefault("grade_cache", {})

            if cache_key in cache:
                passed, results = cache[cache_key]
            else:
                with st.spinner("Grading..."):
                    passed, results = run_tests(
                        active_code,
                        problem.function_name,
                        cases_payload,
                        active_api_key,
                        allow_local=is_local,
                    )
                if not (len(results) == 1 and "error" in results[0]):
                    cache[cache_key] = (passed, results)
                    if len(cache) > 200:
                        cache.pop(next(iter(cache)))
            st.session_state["results"] = (passed, results)
            if current_entry is not None:
                if passed or not current_entry.get("passed"):
                    current_entry["user_code"] = active_code
                if passed and not current_entry.get("passed"):
                    current_entry["passed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                current_entry["passed"] = current_entry.get("passed", False) or passed
                try:
                    if storage_mode == "firestore":
                        firestore_upsert(db, current_entry)
                    elif storage_mode == "file":
                        save_local_history(history)
                except Exception as exc:
                    st.session_state["storage_flash_error"] = f"Save failed: {exc}"
                st.session_state["history"] = history
                st.rerun()

    st.divider()
    st.html('<p class="section-label">Test Results</p>')
    if "results" not in st.session_state:
        st.caption("Run tests to check your solution.")
    else:
        passed, results = st.session_state["results"]
        if len(results) == 1 and "error" in results[0]:
            st.error("Execution error")
            st.code(results[0]["error"], language="text", wrap_lines=True)
        else:
            passed_total = sum(1 for r in results if r["passed"])
            if passed:
                st.success(f"Accepted · {passed_total}/{len(results)} passed")
            else:
                st.error(f"Failed · {passed_total}/{len(results)} passed")

            tab_labels = [
                f"{'Pass' if r['passed'] else 'Fail'} · {'Hidden' if r.get('is_hidden') else 'Case'} {i}"
                for i, r in enumerate(results, start=1)
            ]
            case_tabs = st.tabs(tab_labels)
            for i, (tab, r) in enumerate(zip(case_tabs, results), start=1):
                with tab:
                    if r.get("is_hidden"):
                        st.write("Hidden test passed." if r["passed"] else "Hidden test failed.")
                    else:
                        if i - 1 < len(problem.test_cases):
                            st.html('<p class="field-label">Input</p>')
                            st.code(
                                format_args(problem.test_cases[i - 1].args_json, param_names),
                                language="python",
                                wrap_lines=False,
                            )
                        st.html('<p class="field-label">Expected</p>')
                        st.code(
                            format_value(r["expected"]),
                            language="python",
                            wrap_lines=False,
                        )
                        st.html('<p class="field-label">Actual</p>')
                        st.code(
                            format_value(r["actual"]),
                            language="python",
                            wrap_lines=False,
                        )