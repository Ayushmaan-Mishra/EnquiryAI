"""EnquiryAI's single-page Streamlit interface."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from engine import (AnalysisError, COLUMNS, DEFAULT_MODEL, InputError, MAX_ENQUIRIES,
                    analyse_enquiries, export_csv, parse_csv, prepare_enquiries)

load_dotenv(Path(__file__).with_name(".env"))
st.set_page_config(page_title="EnquiryAI | Customer Enquiry Automation", page_icon="💬", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px 18px;}
[data-testid="stMetricValue"] {font-weight: 650;}
.brand-label {color: #25877e; font-weight: 700; letter-spacing: .06em; font-size: .82rem; text-transform: uppercase;}
</style>
""", unsafe_allow_html=True)

for name, default in {"manual": "", "results": [], "result_signature": (), "upload_version": 0}.items():
    if name not in st.session_state:
        st.session_state[name] = default


def reset():
    st.session_state.manual = ""
    st.session_state.results = []
    st.session_state.result_signature = ()
    st.session_state.upload_version += 1


def load_samples():
    reset()
    sample_path = Path(__file__).with_name("sample_enquiries.csv")
    st.session_state.manual = "\n".join(parse_csv(sample_path.read_bytes()))


st.markdown('<div class="brand-label">EnquiryAI</div>', unsafe_allow_html=True)
st.title("Intelligent Customer Enquiry Automation")
st.write("Categorise enquiries, identify missing details and prepare customer replies for human review.")

configured = bool(os.getenv("GOOGLE_API_KEY", "").strip())
model_name = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
if configured:
    st.caption(f"Gemini configuration: API key present · {model_name} · Drafts only")
else:
    st.warning("Gemini API key is not configured. Add GOOGLE_API_KEY to the local .env file and restart to analyse enquiries.")

st.divider()
st.subheader("Enquiries")
st.caption(f"Enter one enquiry per line, upload a CSV containing an enquiry column, or combine both. Up to {MAX_ENQUIRIES} per batch.")

with st.container(border=True):
    manual_col, csv_col = st.columns([3, 2], gap="large")
    with manual_col:
        manual = st.text_area("Manual enquiries", key="manual", height=220,
                              placeholder="Example: Please share the fees.", label_visibility="visible")
    with csv_col:
        upload = st.file_uploader("Upload CSV", type=["csv"], key=f"upload_{st.session_state.upload_version}")
        st.caption("Required CSV header: enquiry. Each row must contain one enquiry.")
        st.button("Load Sample Enquiries", on_click=load_samples, width="stretch")
        st.button("Clear", on_click=reset, width="stretch")

    lines = manual.splitlines()
    csv_problem = False
    if upload is not None:
        try:
            uploaded = parse_csv(upload.getvalue())
            lines.extend(uploaded)
            st.caption(f"CSV loaded: {len(uploaded)} enquiries.")
        except InputError as exc:
            st.error(str(exc))
            csv_problem = True
    input_count = sum(bool(line.strip()) for line in lines)
    st.caption(f"{input_count} enquiries queued")
    analyse = st.button("Analyse Enquiries", type="primary", width="stretch", disabled=csv_problem)

    if analyse:
        try:
            signature = tuple(e.text for e in prepare_enquiries(lines))
            if signature == st.session_state.result_signature and st.session_state.results:
                st.info("Showing saved results for this exact batch. No additional API request was made.")
            else:
                with st.spinner("Analysing enquiries with Gemini…"):
                    results = analyse_enquiries(list(signature))
                st.session_state.results = results
                st.session_state.result_signature = signature
                st.success(f"Successfully analysed {len(results)} enquiries.")
        except (InputError, AnalysisError) as exc:
            st.error(str(exc))

st.divider()
st.subheader("Analysis results")
results = st.session_state.results
if not results:
    st.info("No results yet. Load the interview samples or enter your own enquiries, then select Analyse Enquiries.")
else:
    current_signature = tuple(line.strip() for line in lines if line.strip())
    if current_signature != st.session_state.result_signature or csv_problem:
        st.info("These are the previous successful results. Analyse the current inputs to update them.")
    high = sum(result.priority == "High" for result in results)
    missing = sum(result.missing_information != "None identified" for result in results)
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Total enquiries", "Categories", "Need clarification", "High priority"],
                                 [len(results), len({r.category for r in results}), missing, high]):
        col.metric(label, value)

    frame = pd.DataFrame([result.as_row() for result in results], columns=COLUMNS)
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={"Enquiry ID": st.column_config.TextColumn(width="small"),
                                "Original Enquiry": st.column_config.TextColumn(width="large"),
                                "Suggested Response": st.column_config.TextColumn(width="large"),
                                "Available Information": st.column_config.TextColumn(width="medium"),
                                "Missing Information": st.column_config.TextColumn(width="medium"),
                                "Recommended Next Action": st.column_config.TextColumn(width="large")})
    st.download_button("Download Results as CSV", export_csv(results), file_name="enquiryai_results.csv",
                       mime="text/csv", width="stretch")

    st.subheader("Individual enquiry details")
    for result in results:
        with st.expander(f"{result.enquiry_id} · {result.category} · {result.priority} priority"):
            st.caption("Original enquiry")
            st.text(result.original_enquiry)
            left, right = st.columns(2)
            left.write("**Available information**")
            left.text(result.available_information)
            right.write("**Missing information**")
            right.text(result.missing_information)
            st.caption(f"Customer type: {result.customer_type}")
            st.write("**Suggested response — review before sending**")
            st.text_area("Draft", value=result.suggested_response, height=130, disabled=True,
                         key=f"draft_{result.enquiry_id}_{hash(result.suggested_response)}", label_visibility="collapsed")
            st.write("**Recommended next action**")
            st.text(result.recommended_next_action)
    st.caption("High priority: organisational training enquiries with an explicitly stated group size of 100 or more. All replies require review.")

st.divider()
st.caption("Pricing, certification catalogue and company policies have not been supplied. No responses are sent automatically.")
