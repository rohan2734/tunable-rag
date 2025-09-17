import os, json, redis
os.environ.update(dict(x.split('=',1) for x in open('.env') if '=' in x))
print("REDIS_URL:", os.environ['REDIS_URL'])
r = redis.Redis.from_url(os.environ['REDIS_URL'])
print("PING:", r.ping())