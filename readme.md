1. docker command
`docker run -d --name redis-local -p 6379:6379 redis:7`
2. uvicorn backend command
`uvicorn backend.app:app --reload --port 8000`
3. celery worker command
`celery -A workers.celery_app.celery_app worker --loglevel=info -c 1`
4. streamlit frontend command
`streamlit run frontend/streamlit_app.py`"# tunable-rag" 
