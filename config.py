import os
from dotenv import load_dotenv

load_dotenv()

UPLOAD_DIR=os.environ["UPLOAD_DIR"].strip()

CHROMA_PERSIST_DIR = os.environ["CHROMA_PERSIST_DIR"].strip()
CHROMA_COLLECTION = os.environ["CHROMA_COLLECTION"].strip()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"].strip()

HF_HOME=os.environ["HF_HOME"].strip()
HF_TOKEN=os.environ["HF_TOKEN"].strip()
HF_EMBEDDING_MODEL_MINI_LM=os.environ["HF_EMBEDDING_MODEL_MINI_LM"]
HF_EMBEDDING_MODEL_MINI_LM_CACHE=os.environ["HF_EMBEDDING_MODEL_MINI_LM_CACHE"]
HF_EMBEDDING_MODEL_GEMMA300M_CACHE=os.environ["HF_EMBEDDING_MODEL_GEMMA300M_CACHE"].strip()
HF_EMBEDDING_MODEL_GEMMA300M = os.environ["HF_EMBEDDING_MODEL_GEMMA300M"].strip()

API_HOST=os.environ["API_HOST"].strip()