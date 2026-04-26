# src/evaluation/benchmark.py

import asyncio
import time
import uuid
import pandas as pd
from src.api.routes import chat
from src.data.unified_dataset import UnifiedCustomerSupportDataset

async def run_full_benchmark(num_samples=1000):
    """Run end-to-end evaluation across all datasets."""
    loader = UnifiedCustomerSupportDataset()
    
    # Load test queries from multiple sources
    test_queries = []
    
    # From chatbot classification dataset
    chatbot_data = loader.datasets["chatbot"]
    for _, row in chatbot_data.head(num_samples // 3).iterrows():
        test_queries.append({
            "query": row["user_message"],
            "expected_intent": row["intent_name"],
            "expected_response": row["chatbot_response"],
            "source": "chatbot"
        })
    
    # From complaint dataset (edge cases)
    complaint_data = loader.datasets["complaint"]
    for _, row in complaint_data.head(num_samples // 3).iterrows():
        test_queries.append({
            "query": row["text"],
            "expected_intent": row["label"],
            "expected_response": None,
            "source": "complaint"
        })
    
    # From ticket dataset
    ticket_data = loader.datasets["ticket"]
    for _, row in ticket_data.head(num_samples // 3).iterrows():
        test_queries.append({
            "query": row["description"],
            "expected_intent": row.get("ticket_type", "other"),
            "expected_response": row.get("resolution"),
            "source": "ticket"
        })
    
    results = []
    
    for test in test_queries:
        start_time = time.time()
        response = await chat({
            "query": test["query"],
            "session_id": f"benchmark_{uuid.uuid4()}"
        })
        latency = time.time() - start_time
        
        results.append({
            "query": test["query"],
            "source": test["source"],
            "expected_intent": test["expected_intent"],
            "actual_intent": response.get("intent"),
            "verifier_confidence": response.get("verification_confidence"),
            "latency_ms": latency * 1000,
            "human_escalated": response.get("action") == "human_handoff"
        })
    
    # Compute aggregate metrics
    df_results = pd.DataFrame(results)
    
    intent_accuracy = (df_results["expected_intent"] == df_results["actual_intent"]).mean()
    avg_latency = df_results["latency_ms"].mean()
    escalation_rate = df_results["human_escalated"].mean()
    
    print(f"""
    ========== BENCHMARK RESULTS ==========
    Intent Accuracy: {intent_accuracy:.2%}
    Average Latency: {avg_latency:.1f}ms
    Escalation Rate: {escalation_rate:.1%}
    =======================================
    """)
    
    return df_results

if __name__ == "__main__":
    asyncio.run(run_full_benchmark())