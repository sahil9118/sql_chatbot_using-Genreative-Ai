from __future__ import annotations

import re
import pandas as pd
import plotly.express as px
import sqlglot
from sqlglot import exp
import streamlit as st

from database import DatabaseError, execute_select_query, get_database_schema, test_database_connection
from groq_client import GroqRequestError, transcribe_audio
from sql_generator import generate_answer, generate_sql
from sql_validator import apply_row_limit, validate_sql

MAX_HISTORY_MESSAGES = 8


@st.cache_data(ttl=20, show_spinner=False)
def _connection_status() -> tuple[bool, str]:
    return test_database_connection()


def _display_turns() -> None:
    for turn_index, turn in enumerate(st.session_state.turns):
        with st.chat_message("user"):
            if turn.get("input_mode") == "voice":
                st.markdown('<div class="voice-mode-badge">🎙️ Spoken question</div>', unsafe_allow_html=True)
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if turn.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(turn["sql"], language="sql")
            result = turn.get("result")
            if isinstance(result, pd.DataFrame):
                with st.expander("Query Result", expanded=True):
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    _chart_controls(result, turn_index)

            # Per-turn discard button
            _, discard_col = st.columns([6, 1])
            with discard_col:
                if st.button("Discard", icon=":material/delete:", key=f"discard_turn_{turn_index}", help="Discard this question and answer"):
                    st.session_state.turns.pop(turn_index)
                    st.session_state.history = []
                    for t in st.session_state.turns:
                        st.session_state.history.extend([
                            {"role": "user", "content": t["question"]},
                            {"role": "assistant", "content": str(t["answer"])},
                        ])
                    st.session_state.history = st.session_state.history[-MAX_HISTORY_MESSAGES:]
                    st.session_state.input_counter += 1
                    st.rerun()


def _enforce_user_requested_limit(sql: str, question: str) -> str:
    """Ensure that if the user explicitly asked for N rows (e.g. top 5), LIMIT N is strictly respected."""
    match = re.search(r'\b(?:top|first|highest|lowest)\s+(\d+)\b', question, re.IGNORECASE)
    if not match:
        match = re.search(r'\b(\d+)\s+(?:customers?|products?|orders?|rows?|items?|records?)\b', question, re.IGNORECASE)

    if match:
        requested_n = int(match.group(1))
        if requested_n > 0:
            try:
                parsed = sqlglot.parse_one(sql, read="mysql")
                parsed.set("limit", exp.Limit(expression=exp.Literal.number(requested_n)))
                return parsed.sql(dialect="mysql")
            except Exception:
                pass
    return sql


AVAILABLE_CHART_TYPES = (
    "Bar",
    "Line",
    "Area",
    "Scatter",
    "Pie",
    "Donut",
    "Histogram",
    "Box",
    "Funnel",
)


def _chart_controls(result: pd.DataFrame, turn_index: int) -> None:
    numeric_columns = result.select_dtypes(include="number").columns.tolist()
    if len(result) < 2 or not numeric_columns or len(result.columns) < 2:
        return

    if not st.checkbox("Generate Chart", key=f"chart_enabled_{turn_index}"):
        return

    dimensions = result.columns.tolist()
    non_numeric = [col for col in dimensions if col not in numeric_columns]
    default_x_idx = dimensions.index(non_numeric[0]) if non_numeric else 0

    metric_cols = [c for c in numeric_columns if not c.lower().endswith("_id")]
    default_y_col = metric_cols[-1] if metric_cols else numeric_columns[-1]
    default_y_idx = numeric_columns.index(default_y_col)

    chart_cols = st.columns([1, 1, 1])
    with chart_cols[0]:
        selected_chart = st.selectbox(
            "Chart type",
            AVAILABLE_CHART_TYPES,
            key=f"chart_type_{turn_index}",
        )
    with chart_cols[1]:
        x_column = st.selectbox(
            "Category or date",
            dimensions,
            index=default_x_idx,
            key=f"chart_x_{turn_index}",
        )
    with chart_cols[2]:
        y_column = st.selectbox(
            "Value / Metric",
            numeric_columns,
            index=default_y_idx,
            key=f"chart_y_{turn_index}",
        )

    if selected_chart == "Pie":
        figure = px.pie(result, names=x_column, values=y_column, template="plotly_white")
    elif selected_chart == "Donut":
        figure = px.pie(result, names=x_column, values=y_column, hole=0.45, template="plotly_white")
    elif selected_chart == "Line":
        figure = px.line(result, x=x_column, y=y_column, markers=True, template="plotly_white")
    elif selected_chart == "Area":
        figure = px.area(result, x=x_column, y=y_column, template="plotly_white")
    elif selected_chart == "Scatter":
        figure = px.scatter(result, x=x_column, y=y_column, template="plotly_white")
    elif selected_chart == "Histogram":
        figure = px.histogram(result, x=y_column, template="plotly_white")
    elif selected_chart == "Box":
        figure = px.box(result, x=x_column, y=y_column, points="all", template="plotly_white")
    elif selected_chart == "Funnel":
        figure = px.funnel(result, x=y_column, y=x_column, template="plotly_white")
    else:
        figure = px.bar(result, x=x_column, y=y_column, text_auto=True, template="plotly_white")

    st.plotly_chart(figure, use_container_width=True)


def _answer_question(question: str) -> dict[str, object]:
    history = st.session_state.history[-MAX_HISTORY_MESSAGES:]
    schema = get_database_schema()
    generated = generate_sql(question, schema, history)

    if not generated["can_answer"]:
        explanation = generated["explanation"] or "The available database schema is not enough to answer that."
        return {"question": question, "answer": explanation, "sql": "", "result": None}

    sql = generated["sql"].strip()
    sql = _enforce_user_requested_limit(sql, question)
    validation = validate_sql(sql)
    if not validation["valid"]:
        return {
            "question": question,
            "answer": "I couldn't safely run the generated query. Please rephrase the question and try again.",
            "sql": sql,
            "result": None,
        }

    safe_sql = apply_row_limit(sql)
    safe_sql = _enforce_user_requested_limit(safe_sql, question)
    result = execute_select_query(safe_sql)
    rows = result.to_dict(orient="records")
    answer = generate_answer(question, safe_sql, rows, history)
    return {"question": question, "answer": answer, "sql": safe_sql, "result": result}


def main() -> None:
    st.set_page_config(page_title="AI SQL Data Assistant", page_icon=":speech_balloon:", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            --bg: #f3f4f6;
            --panel: #eef0f2;
            --sidebar: #edf1f2;
            --sidebar-border: #dfe5ea;
            --text: #1c2430;
            --muted: #687385;
            --green-bg: #dfeee2;
            --green-text: #2b7a4a;
            --input: #e7eaee;
            --button: #dfe3e7;
        }

        html, body, [data-testid="stAppViewContainer"], .stApp {
            background: var(--bg) !important;
            color: var(--text) !important;
        }

        [data-testid="stSidebar"] {
            background: var(--sidebar) !important;
            border-right: 1px solid var(--sidebar-border);
            width: 320px !important;
            min-width: 320px !important;
        }

        [data-testid="stSidebar"] > div {
            padding-top: 0.5rem;
        }

        [data-testid="stVerticalBlock"] {
            gap: 0.8rem !important;
        }

        .block-container {
            padding-top: 1.5rem !important;
            padding-left: 3rem !important;
            padding-right: 3rem !important;
            max-width: 100% !important;
        }

        h1 {
            font-size: 2.8rem !important;
            line-height: 1.1 !important;
            font-weight: 800 !important;
            margin-bottom: 1.5rem !important;
            color: var(--text) !important;
        }

        .stButton > button {
            background: #f1f3f5 !important;
            color: var(--text) !important;
            border: 1px solid #d7dde3 !important;
            border-radius: 0.65rem !important;
            font-weight: 500 !important;
            width: 100% !important;
            justify-content: center !important;
        }

        .stButton > button:hover {
            border-color: #c8ced6 !important;
        }

        .stChatInput {
            margin-top: 1rem !important;
        }

        [data-testid="stChatInput"] {
            background: var(--input) !important;
            border: 1px solid #d9dde2 !important;
            border-radius: 0.8rem !important;
        }

        .voice-mode-badge {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 8px;
            margin-bottom: 6px;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #087f8c;
            background: #e6f6f7;
            border: 1px solid #c2eaed;
        }

        .stSuccess {
            background: var(--green-bg) !important;
            color: var(--green-text) !important;
            border: none !important;
            border-radius: 0.7rem !important;
            padding: 0.8rem 1rem !important;
        }

        .stError {
            border-radius: 0.7rem !important;
        }

        .stInfo {
            background: #eef5ff !important;
            border-radius: 0.7rem !important;
        }

        .main .block-container {
            padding-bottom: 2rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("AI SQL Data Assistant")

    if "turns" not in st.session_state:
        st.session_state.turns = []
    if "history" not in st.session_state:
        st.session_state.history = []
    if "input_counter" not in st.session_state:
        st.session_state.input_counter = 0

    with st.sidebar:
        st.subheader("Database")
        connected, status = _connection_status()
        if connected:
            st.success("Connected")
        else:
            st.error(status)
        if st.button("Clear Chat", icon=":material/delete:", use_container_width=True):
            st.session_state.turns = []
            st.session_state.history = []
            st.session_state.input_counter += 1
            st.rerun()

    _display_turns()



    # Unified chat input with microphone on the left side of the arrow
    chat_submission = st.chat_input(
        "Ask a question about your database...",
        accept_audio=True,
        key=f"chat_input_{st.session_state.input_counter}",
    )

    if chat_submission:
        question = None
        input_mode = "text"

        audio_file = getattr(chat_submission, "audio", None)
        text_content = getattr(chat_submission, "text", "") or ""

        if audio_file is not None:
            audio_bytes = audio_file.getvalue() if hasattr(audio_file, "getvalue") else audio_file.read()
            if audio_bytes:
                with st.spinner("🎙️ Transcribing spoken question with Groq Whisper..."):
                    try:
                        transcription = transcribe_audio(audio_bytes)
                        if transcription and transcription.strip():
                            question = transcription.strip()
                            input_mode = "voice"
                        else:
                            st.warning("Could not detect clear speech in the audio. Please try speaking again.")
                    except GroqRequestError as exc:
                        st.error(f"Voice transcription error: {exc}")
                    except Exception as exc:
                        st.error(f"Audio processing error: {exc}")
        elif text_content.strip():
            question = text_content.strip()
            input_mode = "text"
        elif isinstance(chat_submission, str) and chat_submission.strip():
            question = chat_submission.strip()
            input_mode = "text"

        if question:
            with st.chat_message("user"):
                if input_mode == "voice":
                    st.markdown('<div class="voice-mode-badge">🎙️ Spoken question</div>', unsafe_allow_html=True)
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Checking the schema and preparing a safe query..."):
                    try:
                        turn = _answer_question(question)
                    except DatabaseError as exc:
                        turn = {
                            "question": question,
                            "answer": str(exc),
                            "sql": "",
                            "result": None,
                        }
                    except GroqRequestError as exc:
                        turn = {
                            "question": question,
                            "answer": str(exc),
                            "sql": "",
                            "result": None,
                        }
                    except (ValueError, TypeError):
                        turn = {
                            "question": question,
                            "answer": "Sorry, I couldn't interpret a safe query for that request. Please try rephrasing it.",
                            "sql": "",
                            "result": None,
                        }
                    except Exception:
                        turn = {
                            "question": question,
                            "answer": "Something went wrong while processing that question. Please try again.",
                            "sql": "",
                            "result": None,
                        }

                turn["input_mode"] = input_mode

                st.markdown(str(turn["answer"]))
                if turn.get("sql"):
                    with st.expander("Generated SQL"):
                        st.code(str(turn["sql"]), language="sql")
                result = turn.get("result")
                if isinstance(result, pd.DataFrame):
                    with st.expander("Query Result", expanded=True):
                        st.dataframe(result, use_container_width=True, hide_index=True)
                        _chart_controls(result, len(st.session_state.turns))

            st.session_state.turns.append(turn)
            st.session_state.history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": str(turn["answer"])},
                ]
            )
            st.session_state.history = st.session_state.history[-MAX_HISTORY_MESSAGES:]
            # Increment counter and rerun to reset the voice input section immediately
            st.session_state.input_counter += 1
            st.rerun()


if __name__ == "__main__":
    main()

 #python -m streamlit run app.py 