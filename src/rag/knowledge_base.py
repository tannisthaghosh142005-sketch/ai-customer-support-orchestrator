from sentence_transformers import SentenceTransformer
import numpy as np

class KnowledgeBase:
    def __init__(self):

        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        self.data = [
            {"q": "track order", "a": "Your order is in transit and will arrive in 2 days."},
            {"q": "delivery late", "a": "Your delivery is delayed due to logistics issues."},
            {"q": "refund", "a": "Refunds are processed within 5-7 working days."},
            {"q": "login issue", "a": "Please reset your password using the forgot password option."},
            {"q": "app crash", "a": "Try reinstalling the app or clearing cache."}
        ]

        self.embeddings = self.model.encode([d["q"] for d in self.data])

    def search(self, query):
        q_emb = self.model.encode([query])[0]

        scores = np.dot(self.embeddings, q_emb)
        best_idx = np.argmax(scores)

        return self.data[best_idx]["a"]