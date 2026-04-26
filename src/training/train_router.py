import pandas as pd
import os
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder
import joblib

# ===============================
# 🔹 CONFIG
# ===============================
DATA_PATH = "data/"
MODEL_PATH = "models/intent_classifier/final/"
os.makedirs(MODEL_PATH, exist_ok=True)

# ===============================
# 🔹 SAFE COLUMN SELECTOR
# ===============================
def safe_select(df, text_cols, label_cols):

    df.columns = [c.strip() for c in df.columns]

    text_col = next((c for c in text_cols if c in df.columns), None)
    label_col = next((c for c in label_cols if c in df.columns), None)

    if text_col is None:
        print(f"❌ Text column not found: {df.columns}")
        return None

    df["text"] = df[text_col]

    if label_col is None:
        df["label"] = "general"
    else:
        df["label"] = df[label_col]

    return df[["text", "label"]]


# ===============================
# 🔹 LOADERS
# ===============================
def load_english():
    df = pd.read_csv(DATA_PATH + "english_support_dataset.csv")
    return safe_select(df,
        ["user_query_en", "query", "text"],
        ["intent", "category"]
    )

def load_chatbot():
    df = pd.read_excel(DATA_PATH + "chatbot_dataset.xlsx")
    return safe_select(df,
        ["user_message", "question"],
        ["intent_name", "intent"]
    )

def load_complaints():
    df = pd.read_csv(DATA_PATH + "customer_complaints_train.csv")
    return safe_select(df,
        ["complaint", "text"],
        ["category", "label"]
    )

def load_tickets():
    df = pd.read_csv(DATA_PATH + "customer_support_tickets.csv")
    return safe_select(df,
        ["Ticket Description", "Ticket Subject"],
        ["Ticket Type", "Ticket Priority"]
    )

def load_hindi():
    df = pd.read_csv(DATA_PATH + "hindi_support_dataset.csv")
    return safe_select(df,
        ["user_query_hi"],
        ["intent"]
    )

# ===============================
# 🔹 LOAD DATA
# ===============================
print("📂 Loading datasets...")

dfs = []
for loader in [load_english, load_chatbot, load_complaints, load_tickets, load_hindi]:
    try:
        d = loader()
        if d is not None:
            print(f"✅ Loaded {len(d)} rows from {loader.__name__}")
            dfs.append(d)
    except Exception as e:
        print(f"⚠️ Skipped {loader.__name__}: {e}")

df = pd.concat(dfs, ignore_index=True)
print(f"\n📊 Total combined samples: {len(df)}")

# ===============================
# 🔹 CLEANING + NORMALIZATION
# ===============================
print("🧹 Cleaning data...")

df = df.dropna(subset=["text"])
df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str)

# 🔥 FINAL NORMALIZATION (FIXED)
def normalize_label(label):
    label = label.lower().strip()

    if "refund" in label or "cancel" in label or "product" in label:
        return "post_purchase"

    elif "bill" in label or "payment" in label:
        return "billing"

    elif "technical" in label or "error" in label:
        return "technical"

    elif "account" in label or "login" in label:
        return "account"

    elif "order" in label or "delivery" in label or "shipment" in label:
        return "order"

    else:
        return "general"

df["label"] = df["label"].apply(normalize_label)

df = df.drop_duplicates()

print(f"✅ Cleaned dataset size: {len(df)}")

print("\n📊 Label distribution:")
print(df["label"].value_counts())

# ===============================
# 🔹 BALANCING
# ===============================
print("\n⚖️ Balancing dataset...")

balanced_dfs = []

for label, group in df.groupby("label"):
    sampled = group.sample(
        n=min(len(group), 5000),
        random_state=42
    )
    balanced_dfs.append(sampled)

df = pd.concat(balanced_dfs, ignore_index=True)

print(f"✅ Balanced dataset size: {len(df)}")
print("📊 Labels:", df["label"].unique())

# ===============================
# 🔹 TEXT SIGNAL BOOST
# ===============================
df["text"] = df["text"] + " intent: " + df["label"]

# ===============================
# 🔹 ENCODING LABELS
# ===============================
le = LabelEncoder()
y = le.fit_transform(df["label"])

# ===============================
# 🔹 EMBEDDINGS
# ===============================
print("🤖 Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("⚡ Encoding text...")
X = model.encode(
    df["text"].tolist(),
    show_progress_bar=True,
    batch_size=64
)

# ===============================
# 🔹 TRAIN MODEL
# ===============================
from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42
)

# ===============================
# 🔹 EVALUATION
# ===============================
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\n🧪 Evaluating model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)

print(f"\n🎯 Accuracy: {acc:.4f}")

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\n📉 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ===============================
# 🔹 SAVE MODEL
# ===============================
print("💾 Saving model...")

joblib.dump(clf, MODEL_PATH + "intent_model.pkl")
joblib.dump(le, MODEL_PATH + "label_encoder.pkl")

print("🔥 TRAINING COMPLETED SUCCESSFULLY")