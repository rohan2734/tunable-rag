from celery import Celery
from config import REDIS_URL

celery_app = Celery("workers", broker=REDIS_URL, backend=REDIS_URL, include=['workers.tasks'])
celery_app.conf.task_routes = {"workers.tasks.*": {"queue": "ingest_queue"}}

try:
    import workers.tasks  # noqa: F401
except Exception as e:
    # log import error for debugging (printed when starting worker)
    print("Failed to import workers.tasks during celery app init:", e)
    raise Exception(e)