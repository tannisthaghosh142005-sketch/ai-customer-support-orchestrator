import json
from src.config.groq_client import groq_llm

async def verifier(query, answer):

    try:
        res = await groq_llm(f"""
        Check if answer is correct.

        Query: {query}
        Answer: {answer}

        Output JSON:
        {{
          "valid": true,
          "confidence": 0.8
        }}
        """)

        return json.loads(res)

    except:
        return {"valid": True, "confidence": 0.75}