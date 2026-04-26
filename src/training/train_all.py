# src/training/train_all.py

"""
Complete training pipeline for all 5 datasets.
Run with: python src/training/train_all.py --mode full
"""

import argparse
from src.training.train_intent_classifier import train_intent_classifier
from src.training.train_planner import train_planner_with_lora
from src.training.train_verifier import train_verifier
from src.training.fine_tune_embeddings import fine_tune_embeddings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "router", "planner", "verifier", "embeddings"])
    parser.add_argument("--sample_frac", type=float, default=0.1)
    args = parser.parse_args()
    
    if args.mode in ["full", "router"]:
        print("=== Training Intent Classifier (Semantic Router) ===")
        model, tokenizer = train_intent_classifier(sample_frac=args.sample_frac)
        print("✓ Intent classifier saved to ./models/intent_classifier")
    
    if args.mode in ["full", "planner"]:
        print("=== Training Planner with LoRA ===")
        model = train_planner_with_lora(sample_frac=args.sample_frac)
        print("✓ Planner saved to ./models/planner")
    
    if args.mode in ["full", "verifier"]:
        print("=== Training Verifier ===")
        model = train_verifier(sample_frac=args.sample_frac)
        print("✓ Verifier saved to ./models/verifier")
    
    if args.mode in ["full", "embeddings"]:
        print("=== Fine-tuning Embedding Model ===")
        embed_model = fine_tune_embeddings(sample_frac=args.sample_frac)
        print("✓ Embedding model saved to ./models/embeddings")

if __name__ == "__main__":
    main()