import joblib
import os
import re
from sentence_transformers import SentenceTransformer
import numpy as np

class Router:
    def __init__(self):

        print("⚙️ Router init started...")

        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        base_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../models/intent_classifier/final/")
        )

        self.clf = joblib.load(os.path.join(base_path, "intent_model.pkl"))
        self.le = joblib.load(os.path.join(base_path, "label_encoder.pkl"))

        # 🔥 Precise rules (not generic)
        self.rules = {
            "billing": [
                "charged", "charge", "payment", "refund",
                "debited", "invoice", "billing", "money",
                "double charge", "charged twice"
            ],
            "order": [
                "order", "delivery", "parcel",
                "shipment", "track", "tracking"
            ],
            "technical": [
                "error", "bug", "crash", "not working"
            ],
            "account": [
                "login", "password", "account"
            ]
        }

        print("✅ Router ready")

    # =========================
    # 🔥 RULE ENGINE
    # =========================
    def rule_based(self, query):
        q = query.lower()
        if "charged" in q or "refund" in q or "payment" in q:
            return "billing", 0.95
        for intent, patterns in self.rules.items():
            for p in patterns:
                if p in q:
                    return intent, 0.9

        return None, None

    # =========================
    # 🤖 ML PREDICTION
    # =========================
    def ml_predict(self, query):
        emb = self.model.encode([query])
        probs = self.clf.predict_proba(emb)[0]

        pred_idx = np.argmax(probs)
        confidence = float(probs[pred_idx])
        intent = self.le.inverse_transform([pred_idx])[0]

        return intent, confidence

    # =========================
    # 🚀 MAIN ROUTE
    # =========================
    async def route(self, query):

        print("➡️ Query:", query)

        # 🔥 RULE FIRST
        intent, confidence = self.rule_based(query)

        if not intent:
            intent, confidence = self.ml_predict(query)

        # 🔥 ACTIONS (UX FLOW)
        actions_map = {
            "order": ["Track Order", "Cancel Order", "Delivery Issue"],
            "billing": ["Request Refund", "View Invoice"],
            "technical": ["Fix App Issue", "Contact Support"],
            "account": ["Reset Password", "Unlock Account"]
        }

        return {
            "intent": intent,
            "confidence": round(confidence, 3),
            "actions": actions_map.get(intent, [])
        }