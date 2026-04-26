import redis.asyncio as redis
import json

try:
    r = redis.from_url("redis://localhost:6379")
except:
    r = None

async def get_cache(key):
    if r is None:
        return None
    try:
        val = await r.get(key)
        return json.loads(val) if val else None
    except:
        return None

async def set_cache(key, val):
    if r is None:
        return
    try:
        await r.set(key, json.dumps(val), ex=3600)
    except:
        pass