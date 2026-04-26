# src/training/multi_task_model.py

from transformers import AutoModel, AutoConfig
import torch.nn as nn

class MultiTaskCustomerSupportModel(nn.Module):
    """
    Multi-task model that simultaneously:
    1. Classifies intent (15 classes)
    2. Classifies category (5 classes: order_tracking, payments, etc.)
    3. Predicts confidence score (regression)
    4. Detects hallucination (binary)
    """
    
    def __init__(self, base_model_name="distilbert-base-uncased"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.encoder.config.hidden_size
        
        # Task-specific heads
        self.intent_head = nn.Linear(hidden_size, 15)      # 15 intents
        self.category_head = nn.Linear(hidden_size, 5)     # 5 categories
        self.confidence_head = nn.Linear(hidden_size, 1)   # regression
        self.hallucination_head = nn.Linear(hidden_size, 2) # binary
        
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled = outputs.pooler_output
        
        return {
            "intent_logits": self.intent_head(pooled),
            "category_logits": self.category_head(pooled),
            "confidence_score": self.confidence_head(pooled),
            "hallucination_logits": self.hallucination_head(pooled)
        }
    def compute_multi_task_loss(predictions, labels):
        intent_loss = nn.CrossEntropyLoss()(predictions["intent_logits"], labels["intent"])
        category_loss = nn.CrossEntropyLoss()(predictions["category_logits"], labels["category"])
        confidence_loss = nn.MSELoss()(predictions["confidence_score"], labels["confidence"])
        hallucination_loss = nn.CrossEntropyLoss()(predictions["hallucination_logits"], labels["is_hallucinated"])
    
    # Weighted combination
        total_loss = (
            0.4 * intent_loss +
            0.2 * category_loss +
            0.2 * confidence_loss +
            0.2 * hallucination_loss
        )
        return total_loss