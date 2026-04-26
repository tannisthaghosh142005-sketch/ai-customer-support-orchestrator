from src.tools.rag_tool import retrieve_answer

async def executor(steps):

    results = []

    for step in steps:
        if step["tool"] == "db":
            result = retrieve_answer(step["input"])
        else:
            result = f"No tool found"

        results.append(result)

    return results