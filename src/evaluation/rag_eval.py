# src/evaluation/rag_eval.py

from ragas import evaluate
from ragas.metrics import (
    context_relevancy,
    answer_relevancy,
    faithfulness,
    context_recall
)

def evaluate_rag_pipeline(test_queries, expected_answers, generated_answers, contexts):
    result = evaluate(
        dataset={
            "question": test_queries,
            "answer": generated_answers,
            "contexts": contexts,
            "ground_truth": expected_answers
        },
        metrics=[
            context_relevancy,
            answer_relevancy,
            faithfulness,
            context_recall
        ]
    )
    
    print(f"Context Relevancy: {result['context_relevancy']:.3f}")
    print(f"Answer Relevancy: {result['answer_relevancy']:.3f}")
    print(f"Faithfulness: {result['faithfulness']:.3f}")
    
    return result