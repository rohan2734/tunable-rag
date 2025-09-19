# frontend/streamlit_app.py
import os
import requests
import streamlit as st
from typing import Any, Dict, List, Optional

# ---------------- Config ----------------
API_HOST = os.getenv("API_HOST", "http://localhost:8000").rstrip("/")
ENDPOINTS = {
    "models": f"{API_HOST}/models",
    "upload": f"{API_HOST}/upload",
    "ingest": f"{API_HOST}/ingest",
    "dataset_status": f"{API_HOST}/dataset",  # /dataset/{id}/status
    "query": f"{API_HOST}/api/query",
    "generate": f"{API_HOST}/api/generate",
}

# ---------------- Helpers ----------------
def safe_get_json(url: str, **kwargs):
    try:
        r = requests.get(url, **kwargs)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return None

def safe_post_json(url: str, payload: dict, timeout: int = 60):
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def upload_files_to_backend(files: List[Any]) -> Optional[Dict]:
    if not files:
        return None
    multipart = []
    for f in files:
        content = f.getvalue()
        multipart.append(("files", (f.name, content, f.type or "application/octet-stream")))
    try:
        r = requests.post(ENDPOINTS["upload"], files=multipart, timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Upload failed: {e}")
        return None

def get_dataset_status(dataset_id: str):
    try:
        url = f"{ENDPOINTS['dataset_status']}/{dataset_id}/status"
        r = requests.get(url, timeout=6)
        if r.status_code == 200:
            meta = r.json()
            # normalize keys: prefer collection_name
            if "collection_name" not in meta and "collection_used" in meta:
                meta["collection_name"] = meta["collection_used"]
            return meta
        return None
    except Exception:
        return None

def call_query_api(payload: dict):
    try:
        r = requests.post(ENDPOINTS["query"], json=payload, timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def call_generate_api(payload: dict):
    try:
        r = requests.post(ENDPOINTS["generate"], json=payload, timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

# ---------------- Session defaults ----------------
st.set_page_config(layout="wide", page_title="Tunable RAG — Chat")
st.session_state.setdefault("dataset_id", "default_dataset")
st.session_state.setdefault("uploaded_files", [])
st.session_state.setdefault("collection_name", None)
st.session_state.setdefault("chat_history", [])  # list of {"role","text","meta"}
st.session_state.setdefault("models", [])
st.session_state.setdefault("model_map", {})

# ---------------- Load models on start ----------------
if not st.session_state["models"]:
    mlist = safe_get_json(ENDPOINTS["models"]) or []
    st.session_state["models"] = mlist
    st.session_state["model_map"] = { (m.get("model_id") or m.get("name")): m for m in mlist }

# ---------------- UI ----------------
st.title("Tunable RAG — Chat (Demo)")

# Sidebar: Upload + Ingest + Dataset
with st.sidebar:
    st.header("Upload & Ingest")

    uploaded_files = st.file_uploader("Upload files (pdf/docx/txt)", accept_multiple_files=True, type=["pdf","docx","txt"])
    ds_input = st.text_input("Dataset ID", value=st.session_state["dataset_id"])

    if st.button("Upload"):
        if not uploaded_files:
            st.warning("Choose files first")
        else:
            resp = upload_files_to_backend(uploaded_files)
            if resp and "dataset_id" in resp:
                st.success(f"Uploaded → dataset {resp['dataset_id']}")
                st.session_state["dataset_id"] = resp["dataset_id"]
                st.session_state["uploaded_files"] = resp.get("files", [])

    st.markdown("---")
    st.subheader("Ingest (synchronous)")

    model_options = list(st.session_state["model_map"].keys()) or ["sentence-transformers/all-MiniLM-L6-v2"]
    chosen_model = st.selectbox("Embedding model", model_options, index=0)
    spec = st.session_state["model_map"].get(chosen_model, {})

    cmin = spec.get("chunk_size_min", 64)
    cmax = spec.get("chunk_size_max", 2048)
    chunk_size = st.slider("chunk_size (tokens)", min_value=cmin, max_value=cmax, value=min(256, cmax))
    chunk_overlap = st.slider("chunk_overlap (tokens)", min_value=0, max_value=max(0, chunk_size-1), value=int(chunk_size*0.1))

    if st.button("Start ingest"):
        dataset_id = ds_input.strip() or st.session_state["dataset_id"]
        files_meta = st.session_state.get("uploaded_files", [])
        if not files_meta:
            st.error("No uploaded files metadata available — upload first")
        else:
            payload = {
                "dataset_id": dataset_id,
                "file_ids": [f["file_id"] for f in files_meta],
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
                "embedding_model": spec.get("name") or chosen_model,
            }
            with st.spinner("Running ingest (sync)..."):
                res = safe_post_json(ENDPOINTS["ingest"], payload, timeout=600)
            if res and not res.get("error"):
                st.success("Ingest finished")
                st.json(res)
                # set collection_name if present
                coll = res.get("collection_name") or res.get("collection_used")
                if coll:
                    st.session_state["collection_name"] = coll
                    st.success(f"Collection set: {coll}")
            else:
                st.error(f"Ingest failed: {res.get('error') if res else 'unknown error'}")

    st.markdown("---")
    st.subheader("Dataset / Collection")
    dataset_id_box = st.text_input("Dataset to query", value=st.session_state["dataset_id"], key="dataset_input")
    if st.button("Refresh dataset meta"):
        st.session_state["dataset_id"] = dataset_id_box.strip() or st.session_state["dataset_id"]
        meta = get_dataset_status(st.session_state["dataset_id"])
        if meta and meta.get("collection_name"):
            st.session_state["collection_name"] = meta["collection_name"]
            st.success(f"Collection set to: {meta['collection_name']}")
        else:
            st.warning("No collection found for dataset (ingest may be required)")

    # allow manual override if the auto-populate fails
    coll_val = st.text_input("Collection (auto-filled)", value=st.session_state.get("collection_name") or "")
    if st.button("Set collection manually"):
        st.session_state["collection_name"] = coll_val.strip()
        st.success("Collection updated")

# Main layout: left controls, right chat
left, right = st.columns([1, 2])

with left:
    st.header("Retriever controls")
    # ensure models list populated
    model_for_query = st.selectbox("Model for query/embedding", model_options, index=0)
    top_k = st.slider("top_k", 1, 20, 5)
    fetch_k = st.slider("fetch_k", 5, 200, 50)
    use_mmr = st.checkbox("Use MMR", value=True)
    lambda_mult = st.slider("lambda_mult", 0.0, 1.0, 0.3)
    return_raw = st.checkbox("Return raw candidates (debug)", value=False)

    st.markdown("---")
    st.subheader("Generator (server-side)")
    gen_temperature = st.slider("temperature", 0.0, 1.0, 0.0)
    gen_max_tokens = st.slider("max_tokens", 64, 1024, 256)

with right:
    st.header("Chat")
    # show chat history
    for msg in st.session_state["chat_history"]:
        role = msg.get("role")
        content = msg.get("text")
        meta = msg.get("meta")
        if role == "user":
            st.markdown(f"**You:** {content}")
        else:
            st.markdown(f"**Assistant:** {content}")
        if meta and meta.get("retrieved"):
            st.markdown("**Retrieved snippets (top 3):**")
            for r in meta["retrieved"][:3]:
                md = r.get("metadata", {})
                cite = f"{md.get('file_name','')} {('p.'+str(md.get('page_no'))) if md.get('page_no') else ''}"
                st.write(f"- {cite} (score={r.get('score'):.3f})")
                st.write(r.get("document")[:300])
        st.divider()

    # user input area (use key before any runtime assignment)
    st.session_state.setdefault("user_input", "")
    user_text = st.text_area("Type your question", key="user_input", height=140)

    def send_handler():
        q = st.session_state.get("user_input", "").strip()
        if not q:
            st.warning("Type a question first")
            return

        st.session_state["chat_history"].append({"role": "user", "text": q, "meta": None})

        collection_name = st.session_state.get("collection_name")
        if not collection_name:
            st.session_state["chat_history"].append({"role": "assistant", "text": "No collection set. Run ingest or set collection manually.", "meta": None})
            st.session_state["user_input"] = ""
            return

        payload = {
            "query": q,
            "dataset_id": st.session_state.get("dataset_id", "default_dataset"),
            "model_id": model_for_query,
            "collection_name": collection_name,
            "k": int(top_k),
            "fetch_k": int(fetch_k),
            "use_mmr": bool(use_mmr),
            "lambda_mult": float(lambda_mult),
            "return_raw_candidates": bool(return_raw),
        }

        with st.spinner("Retrieving..."):
            qres = call_query_api(payload)
        if not qres or qres.get("error"):
            err = qres.get("error") if qres else "unknown"
            st.session_state["chat_history"].append({"role": "assistant", "text": f"Retrieval failed: {err}", "meta": None})
            st.session_state["user_input"] = ""
            return

        results = qres.get("results", [])
        timings = qres.get("timings_ms", {})
        st.session_state["chat_history"][-1]["meta"] = {"retrieved": results, "timings": timings}

        # call server generator
        gen_payload = {
            "question": q,
            "context_docs": results,
            "temperature": float(gen_temperature),
            "max_tokens": int(gen_max_tokens),
        }
        with st.spinner("Generating answer..."):
            gen_res = call_generate_api(gen_payload)

        answer_text = None
        if gen_res is None or gen_res.get("error"):
            answer_text = f"Generator error: {gen_res.get('error') if gen_res else 'no response'}"
        else:
            answer_text = gen_res.get("answer", "No answer returned")

        st.session_state["chat_history"].append({"role": "assistant", "text": answer_text, "meta": {"source": "server_generate"}})
        st.session_state["user_input"] = ""

    st.button("Send", on_click=send_handler)
    if st.button("Clear chat"):
        st.session_state["chat_history"] = []

    st.markdown("---")
    st.caption(f"Dataset: {st.session_state.get('dataset_id','default_dataset')}  ·  Collection: {st.session_state.get('collection_name') or 'none'}")

# ---------------- Debug ----------------
with st.expander("Debug / session"):
    st.json({
        "dataset_id": st.session_state.get("dataset_id"),
        "collection_name": st.session_state.get("collection_name"),
        "uploaded_files": st.session_state.get("uploaded_files"),
        "models": [m.get("model_id") or m.get("name") for m in st.session_state.get("models", [])],
        "chat_history_len": len(st.session_state.get("chat_history", [])),
    })
