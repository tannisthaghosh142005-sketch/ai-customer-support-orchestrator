import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

df = pd.read_csv("data/english_support_dataset.csv")

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = df["user_query_en"].tolist()
embeddings = model.encode(texts)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))


def retrieve_answer(query):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, k=1)
    return df.iloc[I[0][0]]["bot_response_en"]