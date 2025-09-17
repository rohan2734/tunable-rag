from workers.celery_app import celery_app
from celery.result import AsyncResult
tid = "6432d084-cbfe-45b1-9728-6bcb2e968e83"
r = AsyncResult(tid, app=celery_app)
print("STATE:", r.state)
print("INFO  :", r.info)