import sys
import os

# 🔥 FIX PYTHON PATH (VERY IMPORTANT)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import uuid
import time

# 🔥 IMPORT REAL DATABASE
from src.db.fake_db import ORDERS

st.set_page_config(page_title="AI Support", layout="wide")

# =========================
# 📘 ABOUT PANEL
# =========================
with st.expander("📘 About + How to Use (Start Here)", expanded=False):
    st.markdown("""
### 🚀 AI Customer Support System

This system simulates real-world customer support using:
- Machine Learning + Rule Engine
- Session memory
- Order tracking system

---

### 💡 Example Queries

📦 Orders  
- Where is my order?  
- track order ORD101  
- My delivery is late  

💳 Billing  
- I was charged twice  
- Refund not received  

🔐 Account  
- I can't login  

⚙️ Technical  
- App is not working  

---

### 🎯 How to Use

1. Ask naturally  
2. Follow instructions  
3. Provide details when asked  

👉 No technical knowledge required
""")

# =========================
# 🔐 LOGIN SYSTEM
# =========================
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    st.title("🔐 Login to Customer Support")

    email = st.text_input("Enter your email")

    if st.button("Login"):
        if "@" in email:
            st.session_state.user = email.lower()
            st.rerun()
        else:
            st.error("Please enter a valid email")

    st.stop()

st.success(f"👤 Logged in as: {st.session_state.user}")

if st.button("🚪 Logout"):
    st.session_state.user = None
    st.rerun()

# =========================
# 🔐 SESSION ID
# =========================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# =========================
# 📁 SIDEBAR HISTORY
# =========================
st.sidebar.title("📁 Conversations")

if "history" not in st.session_state:
    st.session_state.history = []

if st.sidebar.button("🆕 New Chat"):
    st.session_state.messages = []

for chat in st.session_state.history[-10:]:
    st.sidebar.write(chat[:40])

# =========================
# 🎯 HEADER
# =========================
st.title("🤖 AI Customer Support Orchestrator")

# =========================
# 💬 CHAT STATE
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "👋 Hello! How can I help you today?"}
    ]

# =========================
# 🔁 HANDLE BUTTON CLICK
# =========================
if "pending_query" in st.session_state:
    user_input = st.session_state.pop("pending_query")
else:
    user_input = None

# =========================
# 🔧 API CALL
# =========================
def call_api(query):
    return requests.post(
        "http://127.0.0.1:8000/chat",
        json={
            "query": query,
            "session_id": st.session_state.session_id,
            "user": st.session_state.user
        },
        timeout=60
    ).json()

# =========================
# 💬 DISPLAY CHAT
# =========================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =========================
# 💬 USER INPUT
# =========================
new_input = st.chat_input("Type your message...")

if new_input:
    user_input = new_input

# =========================
# 💬 PROCESS CHAT
# =========================
if user_input:

    st.session_state.history.append(user_input)

    # USER MESSAGE
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # ASSISTANT RESPONSE
    with st.chat_message("assistant"):

        with st.spinner("🤖 Processing your request..."):
            result = call_api(user_input)

        message = result.get("message", "Something went wrong")
        intent = result.get("intent", "general")
        confidence = result.get("confidence", 0)

        # 🔥 TYPING EFFECT
        placeholder = st.empty()
        text = ""

        for word in message.split():
            text += word + " "
            placeholder.markdown(text)
            time.sleep(0.02)

        # =========================
        # 🎯 ORDER BUTTONS
        # =========================
        if intent == "order" and "order id" in message.lower():

            st.markdown("### Choose an action:")

            col1, col2 = st.columns(2)

            if col1.button("📦 Track Order"):
                st.session_state.pending_query = "track order"
                st.rerun()

            if col2.button("❌ Cancel Order"):
                st.session_state.pending_query = "cancel order"
                st.rerun()

        st.caption(f"Intent: {intent} | Confidence: {round(confidence,2)}")

        # SAVE RESPONSE
        st.session_state.messages.append({
            "role": "assistant",
            "content": message
        })

# =========================
# 📊 DASHBOARD (REAL DATA)
# =========================
st.markdown("---")
st.subheader("📊 Your Orders")

# 🔥 FILTER USER ORDERS
user_orders = {
    k: v for k, v in ORDERS.items()
    if v["user"] == st.session_state.user
}

if user_orders:

    df = pd.DataFrame.from_dict(user_orders, orient="index")
    df.reset_index(inplace=True)
    df.rename(columns={"index": "OrderID"}, inplace=True)

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            px.pie(df, names="status", title="Order Status Distribution"),
            use_container_width=True
        )

    with col2:
        st.plotly_chart(
            px.bar(df, x="city", color="status", title="Orders by City"),
            use_container_width=True
        )

    st.dataframe(df, use_container_width=True)

    st.info(f"""
💡 Insights:
- Total Orders: {len(df)}
- Most common status: {df['status'].mode()[0]}
- Cities covered: {df['city'].nunique()}
""")

else:
    st.warning("No orders found for this account")
    st.info("💡 Try logging in with another user like tannistha@gmail.com")