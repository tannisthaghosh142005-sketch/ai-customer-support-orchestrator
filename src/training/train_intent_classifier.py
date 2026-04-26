# src/training/train_intent_classifier.py

import argparse
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

def load_labeled_data():
    """Load only datasets with intent labels (chatbot + complaint)"""
    # Load chatbot dataset
    chatbot_df = pd.read_excel("data/chatbot_dataset.xlsx")
    chatbot_df = chatbot_df.rename(columns={
        'user_message': 'query',
        'intent_name': 'intent'
    })
    chatbot_df = chatbot_df[['query', 'intent']].dropna()
    
    # Load complaint dataset
    train_df = pd.read_csv("data/customer_complaints_train.csv")
    test_df = pd.read_csv("data/customer_complaints_test.csv")
    complaint_df = pd.concat([train_df, test_df], ignore_index=True)
    complaint_df = complaint_df.rename(columns={
        'text': 'query',
        'label': 'intent'
    })
    complaint_df = complaint_df[['query', 'intent']].dropna()
    
    # Combine
    combined = pd.concat([chatbot_df, complaint_df], ignore_index=True)
    print(f"Total labeled examples: {len(combined)}")
    print(f"Intent distribution:\n{combined['intent'].value_counts()}")
    return combined

def train_intent_classifier():
    # 1. Load labeled data
    df = load_labeled_data()
    
    # 2. Create label mapping
    unique_intents = sorted(df['intent'].unique())
    label2id = {label: i for i, label in enumerate(unique_intents)}
    id2label = {i: label for label, i in label2id.items()}
    print(f"\nNumber of intent classes: {len(unique_intents)}")
    
    # 3. Convert to Hugging Face Dataset
    dataset = Dataset.from_pandas(df)
    
    # 4. Train/val/test split (80/10/10)
    train_test = dataset.train_test_split(test_size=0.2, seed=42)
    val_test = train_test['test'].train_test_split(test_size=0.5, seed=42)
    dataset_dict = DatasetDict({
        'train': train_test['train'],
        'validation': val_test['train'],
        'test': val_test['test']
    })
    
    # 5. Load tokenizer and model
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(unique_intents),
        id2label=id2label,
        label2id=label2id
    )
    
    # 6. Tokenization
    def tokenize_function(examples):
        return tokenizer(
            examples["query"],
            padding="max_length",
            truncation=True,
            max_length=128
        )
    
    # Map label names to IDs
    def add_label_ids(example):
        example['label'] = label2id[example['intent']]
        return example
    
    dataset_dict = dataset_dict.map(add_label_ids)
    tokenized_datasets = dataset_dict.map(tokenize_function, batched=True)
    
    # 7. Training arguments (fixed: eval_strategy instead of evaluation_strategy)
    training_args = TrainingArguments(
        output_dir="./models/intent_classifier",
        eval_strategy="epoch",          # Changed from evaluation_strategy
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=10,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_dir="./logs",
        logging_steps=10,
        fp16=False,  # Set to True if GPU available
        report_to="none"
    )
    
    # 8. Metrics
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1_macro": f1_score(labels, predictions, average="macro"),
            "f1_weighted": f1_score(labels, predictions, average="weighted")
        }
    
    # 9. Trainer (removed tokenizer argument)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    # 10. Train
    print("\nStarting training...")
    trainer.train()
    
    # 11. Save final model and tokenizer separately
    model.save_pretrained("./models/intent_classifier/final")
    tokenizer.save_pretrained("./models/intent_classifier/final")
    
    # 12. Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"Test Accuracy: {test_results['eval_accuracy']:.4f}")
    print(f"Test F1-macro: {test_results['eval_f1_macro']:.4f}")
    
    return model, tokenizer

if __name__ == "__main__":
    train_intent_classifier()