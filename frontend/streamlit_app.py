# frontend/streamlit_app.py
import streamlit as st
import requests
import time
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import API_HOST

API_BASE = API_HOST.rstrip("/")

st.set_page_config(page_title="Tunable RAG Demo — Embedding", layout="centered")
st.title("Tunable RAG Demo — Embedding")

try:
    models = requests.get(f"{API_BASE}/models").json()
    model_names = [m["name"] for m in models]
except Exception:
    model_names = ["demo-random"]

with st.form("upload_form"):
    st.subheader("1) Model & chunk params")
    model = st.selectbox("Embedding model", model_names)
    chunk_size = st.slider("chunk_size (tokens)", 128, 2048, 500, step=64)
    chunk_overlap = st.slider("chunk_overlap (tokens)", 0, chunk_size // 2, 100, step=8)

    st.subheader("2) Upload files")
    uploaded_files = st.file_uploader("Choose PDF / DOCX  (multiple)", accept_multiple_files=True)

    submitted = st.form_submit_button("Upload & Start Ingest")
    if submitted:
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploaded_files]
            try:
                resp = requests.post(f"{API_BASE}/upload", files=files)
                print(f"resp of upload to frontend {resp}")
                resp.raise_for_status()
            except Exception as e:
                st.error(f"Upload failed: {e}")
            else:
                json_resp = resp.json()
                print(f"json_resp: {json_resp}")
                dataset_id = json_resp["dataset_id"]
                st.success(f"Uploaded dataset {dataset_id} with {len(json_resp['files'])} files.")
                file_ids = [fi["file_id"] for fi in json_resp["files"]]
                ingest_payload = {
                    "dataset_id": dataset_id,
                    "file_ids": file_ids,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "embedding_model": model
                }
                try:
                    resp2 = requests.post(f"{API_BASE}/ingest", json=ingest_payload)
                    print(f"resp2:{resp2}")
                    resp2.raise_for_status()
                except Exception as e:
                    st.error(f"Ingest start failed: {e}")
                else:
                    task = resp2.json().get("task_id")
                    st.info(f"Ingest started. Task id: {task}")
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    while True:
                        t = requests.get(f"{API_BASE}/task/{task}").json()
                        state = t.get("state")
                        meta = {}
                        if "progress" in t:
                            meta = {"progress": t.get("progress")}
                        else:
                            meta = t.get("meta") or {}
                        pct = meta.get("progress", 0)
                        progress_bar.progress(int(pct))
                        status_text.text(f"State: {state} — file: {meta.get('current_file')} — file_progress: {meta.get('file_progress')}")
                        if state in ("SUCCESS", "FAILURE"):
                            break
                        time.sleep(1)
                    st.success("Ingest finished.")
                    st.write("Task info:", t)
