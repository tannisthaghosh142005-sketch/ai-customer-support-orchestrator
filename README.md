# 🤖 AI Customer Support Orchestrator

An AI-powered customer support system that simulates real-world customer interactions using Machine Learning, rule-based logic, and session memory.

---

## 🚀 Features

* 🔍 Intent Classification (ML + Rule Engine)
* 💬 Real-time Chat Interface (Streamlit)
* 📦 Order Tracking System (User-based)
* 🔐 Login System (Session-aware)
* 🧠 Multi-step Conversational Flow
* 📊 Interactive Dashboard (Plotly)

---

## 🧠 Tech Stack

* Python
* FastAPI (Backend)
* Streamlit (Frontend)
* Scikit-learn (ML)
* Sentence Transformers
* Plotly

---
## 📊 Datasets Used

The system is trained and evaluated on multiple real-world and synthetic customer support datasets:

| Dataset                                          | Key Features                                                   | Best Use in This System                                        | Link                                                                                 |
| ------------------------------------------------ | -------------------------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Customer Support on Twitter                      | ~1M+ real conversation snippets between users and brands       | Dialogue handling, multi-turn context, Planner/Verifier agents | https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter            |
| Customer Service Conversations (English + Hindi) | ~1M synthetic query-response pairs with labeled intents        | Intent classification (Router), response generation (Executor) | https://www.kaggle.com/datasets/kausr25/customer-support-conversations               |
| Customer Support Ticket Dataset                  | 8k+ real support tickets with subject, description, priority   | Tool integration, ticket simulation, backend workflows         | https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset             |
| Chatbot Text Classification Dataset              | Conversational dataset with intent labels                      | End-to-end benchmarking of chatbot pipeline                    | https://www.kaggle.com/datasets/bitext/customer-support-llm-chatbot-training-dataset |
| Customer Complaint Classification Dataset        | ~6k labeled complaints (Billing, Technical, Account, Delivery) | Verifier agent, fallback system, escalation logic              | https://www.kaggle.com/datasets/ashishpatel26/customer-support-dataset               |

---

## 🧠 Why Multiple Datasets?

Instead of relying on a single dataset, this system combines multiple sources to simulate **real-world complexity**:

* 🧩 Multi-intent classification
* 🔄 Multi-turn conversations
* 🌐 Multilingual understanding
* 🛠️ Structured + unstructured data handling

👉 This makes the orchestrator closer to **production-grade customer support systems**.

### 📌 Note
Datasets are not included in this repository due to size constraints.  
Please download them from the links above and place them in the `/data` folder.
## 💡 Example Queries

* Where is my order?
* Track order ORD101
* I was charged twice
* I can't login

---

## ⚙️ How to Run

### 1. Backend

```bash
python -m uvicorn src.api.main:app --reload
```

### 2. Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📊 Insights

* Most issues are post-purchase & billing related
* Multi-step flows improve resolution accuracy
* Hybrid (rule + ML) approach boosts performance

---

## 👩‍💻 Author

Tannistha Ghosh

