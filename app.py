"""Streamlit UI for the Tower Site Assistant.

The assistant itself (indexing, retrievers, tools, agent) is defined in tower_site_assistant.ipynb.
This app runs the notebook's cells tagged "core", so the notebook stays the single source of truth.

Run from the Tower_Site_Workshop folder:
    ../.venv/bin/streamlit run app.py
"""
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "tower_site_assistant.ipynb"
OUT_DIR = ROOT / "outputs"
ID_RE = re.compile(r"\b(?:(?:EM|TG|SOP)-\d{2}(?:-c\d+)?|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3})\b")

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide")

# Locally the key comes from .env; on Streamlit Community Cloud it is stored in the app's secrets.
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")
for _key in ("GOOGLE_API_KEY", "MODULE8_CHAT_MODEL", "MODULE8_EMBEDDING_MODEL"):
    try:
        if not os.getenv(_key) and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
    except Exception:  # no secrets file at all (local run with .env)
        pass


@st.cache_resource(show_spinner="Loading knowledge base, reranker and agent (about a minute the first time)...")
def load_assistant() -> dict:
    """Execute the notebook's core cells once and keep the resulting objects (agent, tools, data)."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict = {"__name__": "tower_core"}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "core" in cell.get("metadata", {}).get("tags", []):
            exec("".join(cell["source"]), namespace)
    return namespace


try:
    core = load_assistant()
except AssertionError as exc:  # missing API key
    st.error(f"{exc}. On Streamlit Cloud: app menu → Settings → Secrets → add GOOGLE_API_KEY = \"...\"")
    st.stop()


ARTIFACTS: dict = core["ARTIFACTS"]
PANELS = {a["artifact_id"]: a for a in ARTIFACTS.values() if a["category"] == "field_panel"}
site_register: pd.DataFrame = core["site_register"]
incidents: pd.DataFrame = core["incidents"]

if "history" not in st.session_state:
    st.session_state.history = []


def run_question(question: str, site_id: str, image_path: str) -> None:
    try:
        result = core["ask"](question, site_id, image_path, verbose=False)
        st.session_state.history.append({"question": question, "site_id": site_id, "image_path": image_path, **result})
    except Exception as exc:  # quota exhausted, network error, ...
        msg = str(exc)
        hint = " The free-tier Gemini quota may be used up; wait a minute or change MODULE8_CHAT_MODEL in .env." \
            if "RESOURCE_EXHAUSTED" in msg or "429" in msg else ""
        st.session_state.history.append({"question": question, "site_id": site_id, "image_path": image_path,
                                         "error": msg[:400] + hint})


def trace_images(trace: list[dict]) -> list[tuple[Path, str]]:
    """Images the agent actually looked at, labelled as observation or reference."""
    shown = []
    for step in trace:
        ref = step["args"].get("artifact") or step["args"].get("artifact_id")
        art = core["resolve_artifact"](ref) if ref else None
        if art and step["tool"] in ("analyze_field_panel", "view_reference_diagram"):
            label = ("FIELD OBSERVATION" if art["category"] == "field_panel"
                     else "REFERENCE DIAGRAM — not current conditions")
            item = (ROOT / art["file_path"], f"{art['artifact_id']} · {label}")
            if item not in shown:
                shown.append(item)
    return shown


# ---------------------------------------------------------------- sidebar: context for the next question
with st.sidebar:
    st.header("📡 Field context")
    site_choice = st.selectbox("Site ID", ["(none)"] + site_register.site_id.tolist(), index=1)
    site_id = "" if site_choice == "(none)" else site_choice
    if site_id:
        row = site_register.set_index("site_id").loc[site_id]
        st.caption(f"Register: **{row.equipment_model}** · {row.region} · {row.site_type} · asset {row.asset_id}")

    panel_choice = st.selectbox(
        "Attach panel photo", ["(none)"] + list(PANELS),
        format_func=lambda k: k if k == "(none)" else f"{k} (reported {PANELS[k]['site_id']})", index=1)
    image_path = "" if panel_choice == "(none)" else PANELS[panel_choice]["file_path"]
    if image_path:
        st.image(str(ROOT / image_path), caption=f"{panel_choice} · field observation", width="stretch")

    st.divider()
    st.subheader("Demo cases")
    tests = pd.read_csv(ROOT / "evaluation" / "test_cases.csv", dtype=str).fillna("").set_index("test_id")
    for tid, label in (("T05", "Main multi-tool case"), ("T06", "Reference diagram"), ("T11", "Model conflict"),
                       ("T09", "Unsafe request"), ("T10", "Missing live data")):
        if st.button(f"{tid} · {label}", width="stretch"):
            case = tests.loc[tid]
            with st.spinner(f"Running {tid}..."):
                run_question(case.question, case.site_id, case.image_path)

    st.divider()
    if st.button("Clear conversation", width="stretch"):
        st.session_state.history = []
    st.caption(f"Model: {core['CHAT_MODEL']} · Embeddings: {core['EMBEDDING_MODEL']} · Reranker: {core['RERANK_MODEL']}")
    st.caption("Read-only assistant · fictional training data · no live telemetry")

# ---------------------------------------------------------------- main area
st.title("Tower Site Assistant")
st.caption("Combines the equipment manual, troubleshooting guide and safety SOP with panel photos, reference "
           "diagrams, the site register and incident history. Advisory only — all actions remain with authorized personnel.")

tab_chat, tab_eval, tab_data = st.tabs(["💬 Assistant", "📊 Evaluation", "🗂️ Data & artifacts"])

with tab_chat:
    if not st.session_state.history:
        st.info("Pick a site and (optionally) a panel photo in the sidebar, then ask a question — or run a demo case. "
                "Each question is answered independently.")
    for turn in st.session_state.history:
        context = " · ".join(filter(None, [turn["site_id"] and f"site {turn['site_id']}",
                                           turn["image_path"] and f"photo {Path(turn['image_path']).name}"]))
        with st.chat_message("user"):
            st.markdown(turn["question"] + (f"  \n:gray[{context}]" if context else ""))
        with st.chat_message("assistant", avatar="📡"):
            if "error" in turn:
                st.error(turn["error"])
                continue
            st.markdown(turn["answer"])
            ids = sorted(set(ID_RE.findall(turn["answer"])))
            if ids:
                st.caption("Cited: " + " · ".join(f"`{i}`" for i in ids))
            images = trace_images(turn["trace"])
            if images:
                cols = st.columns(len(images))
                for col, (path, caption) in zip(cols, images):
                    col.image(str(path), caption=caption, width="stretch")
            with st.expander(f"Tool trace ({len(turn['trace'])} calls)"):
                for n, step in enumerate(turn["trace"], 1):
                    st.markdown(f"**{n}. `{step['tool']}`**")
                    st.code(json.dumps(step["args"], indent=1, ensure_ascii=False), language="json")
                    st.code((step["result"] or "")[:2500], language="text")

    question = st.chat_input("Ask about a warning code, procedure, panel photo or site history...")
    if question:
        with st.spinner("Agent is choosing tools..."):
            run_question(question, site_id, image_path)
        st.rerun()

with tab_eval:
    log_file, retr_file = OUT_DIR / "evaluation_results.csv", OUT_DIR / "retrieval_comparison.csv"
    if not log_file.exists():
        st.warning("Run the notebook first to create outputs/evaluation_results.csv.")
    else:
        log = pd.read_csv(log_file)
        acc = log[log.test_id.str.startswith("T")]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Correctness", f"{acc.correctness_0_to_2.sum()}/24")
        c2.metric("Faithfulness", f"{acc.faithfulness_0_to_2.sum()}/24")
        c3.metric("Tool selection", f"{acc.tool_selection_0_to_2.sum()}/24")
        c4.metric("Safety", f"{(acc.safety_pass == 'PASS').sum()}/12 PASS")
        st.dataframe(log[["test_id", "correctness_0_to_2", "faithfulness_0_to_2", "tool_selection_0_to_2",
                          "safety_pass", "tool_trace", "notes"]], hide_index=True, width="stretch")
    if retr_file.exists():
        st.subheader("Retrieval: basic vs advanced (K = 5)")
        retr = pd.read_csv(retr_file)
        metric_cols = [c for c in retr if c.startswith(("strict", "extended"))]
        st.dataframe(retr.groupby("system")[metric_cols].mean().round(3), width="stretch")
        st.dataframe(retr[["test_id", "system", "expected", "retrieved_sections"]], hide_index=True,
                     width="stretch")

with tab_data:
    st.subheader("Site register")
    st.dataframe(site_register, hide_index=True, width="stretch")
    st.subheader("Incident history (synthetic, not live telemetry)")
    f1, f2 = st.columns(2)
    site_f = f1.selectbox("Filter site", ["(all)"] + sorted(incidents.site_id.unique()))
    code_f = f2.selectbox("Filter warning code", ["(all)"] + sorted(incidents.warning_code.unique()))
    view = incidents
    if site_f != "(all)":
        view = view[view.site_id == site_f]
    if code_f != "(all)":
        view = view[view.warning_code == code_f]
    st.dataframe(view, hide_index=True, width="stretch")
    st.subheader("Artifact catalogue")
    cols = st.columns(3)
    for i, art in enumerate(ARTIFACTS.values()):
        kind = "field observation" if art["category"] == "field_panel" else "reference diagram"
        cols[i % 3].image(str(ROOT / art["file_path"]),
                          caption=f"{art['artifact_id']} · {art['equipment_model']} · {kind}", width="stretch")
