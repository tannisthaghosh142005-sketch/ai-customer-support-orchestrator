import json
from src.config.groq_client import groq_llm

async def planner(query):

    prompt = f"""
    You are an AI planner.
    Break the query into actionable steps using tools.
    Available tools:
    - search
    - db
    Return STRICT JSON:
    {{
       "steps": [
         {{"tool": "db", "input": "{query}"}}
        ],
       "confidence": 0.9
    }}
    """

    res = await groq_llm(prompt)

    try:
        return json.loads(res)
    except:
        print("⚠️ Planner JSON failed:", res)
        return {
            "steps": [{"tool": "search", "input": query}],
            "confidence": 0.5
        }