from fastapi import FastAPI
from pydantic import BaseModel
import time
import re

# 🔥 IMPORTANT (fix import issues if any)
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.router.router import Router
from src.db.fake_db import (
    create_session,
    get_session,
    set_email,
    set_order,
    ORDERS
)

# =========================
# 🚀 FASTAPI APP (CRITICAL)
# =========================
app = FastAPI()

router = Router()

# =========================
# 📦 REQUEST MODEL
# =========================
class Query(BaseModel):
    query: str
    session_id: str
    user: str


# =========================
# 💬 HUMAN RESPONSE STYLE
# =========================
def polite(msg):
    return f"{msg}\n\n🙏 We appreciate your patience."


# =========================
# 🧠 CHAT ENDPOINT
# =========================
@app.post("/chat")
async def chat(q: Query):

    query = q.query.strip()
    session_id = q.session_id
    user = q.user.lower()

    print(f"➡️ Query: {query} | User: {user}")

    # =========================
    # 🔐 SESSION SETUP
    # =========================
    create_session(session_id)
    session = get_session(session_id)

    # =========================
    # 🎯 INTENT DETECTION
    # =========================
    route_data = await router.route(query)
    intent = route_data["intent"]
    confidence = route_data["confidence"]

    # =========================
    # 🔄 HANDLE USER INPUT
    # =========================

    # EMAIL
    if "@" in query and "." in query:
        set_email(session_id, query)
        session = get_session(session_id)

    # =========================
    # 🔄 HANDLE ORDER ID (SMART)
    # =========================
    order_match = re.search(r"(ord\d+)", query.lower())

    if order_match:
        order_id = order_match.group(1).upper()
        set_order(session_id, order_id)
        session = get_session(session_id)

    # 🔥 FORCE intent to order
    intent = "order"

    # =========================
    # 🔐 ACCOUNT FLOW
    # =========================
    if intent == "account":

        if not session.get("email"):
            message = polite(
                "🔐 Sorry for the inconvenience, ma'am.\n\n"
                "Could you kindly share your registered email ID?"
            )
        else:
            message = polite(
                f"✅ Thank you, ma'am.\n\n"
                f"We've identified your account: {session['email']}\n\n"
                "🔑 A password reset link has been sent."
            )
    elif intent == "billing":
        if not session.get("order_id"):
            if "charged" in query.lower() or "charged twice" in query.lower():
                message = polite(
                    "💰 I understand you were charged twice. Please share the Order ID."
                )
            else:
                message = polite(
                    "💳 For billing inquiries, please provide the Order ID."
                )
        else:
            order_id = session["order_id"]
            if order_id not in ORDERS or ORDERS[order_id]["user"] != user:
                message = polite(
                    "❌ This order does not belong to your account."
                )
            else:
                amount = ORDERS[order_id]["amount"]
                message = polite(
                    f"💰 For Order {order_id}, a refund of ₹{amount} has been initiated."
                )
    # =========================
    # 📦 ORDER FLOW
    # =========================
    elif intent == "order":

        # 🔥 Filter only user orders
        user_orders = {
            k: v for k, v in ORDERS.items()
            if v["user"] == user
        }

        # Step 1: ask action
        if not session.get("order_id") and "track" not in query.lower():
            message = (
                "📦 I can help you with your order.\n\n"
                "👉 Please type:\n"
                "- track order\n"
                "- cancel order\n"
                "- order status"
            )

        # Step 2: ask order id
        elif not session.get("order_id"):
            message = "📍 Please provide your Order ID (e.g., ORD101)."

        # Step 3: show result
        else:
            order_id = session["order_id"]

            if order_id not in user_orders:
                message = "❌ This order does not belong to your account."
            else:
                order = user_orders[order_id]

                # 🔥 Real feel delay
                time.sleep(1.5)

                message = polite(
                    f"🚚 Here are your order details:\n\n"
                    f"📦 Order ID: {order_id}\n"
                    f"📍 City: {order['city']}\n"
                    f"📊 Status: {order['status']}\n"
                    f"📅 ETA: {order['eta']}"
                )

    # =========================
    # 💳 BILLING FLOW
    # =========================
    elif intent == "billing":

        message = polite(
            "💳 We understand your billing concern.\n\n"
            "💰 Refund (if applicable) will be processed within 5–7 business days."
        )

    # =========================
    # ⚙️ TECHNICAL FLOW
    # =========================
    elif intent == "technical":

        message = polite(
            "⚙️ We're sorry for the inconvenience.\n\n"
            "Please try:\n"
            "- Restarting the app\n"
            "- Clearing cache\n\n"
            "If the issue persists, our team will assist you shortly."
        )

    # =========================
    # 🤝 GENERAL
    # =========================
    else:
        message = "🙂 Could you please provide more details?"

    # =========================
    # 📤 RESPONSE
    # =========================
    return {
        "intent": intent,
        "confidence": round(confidence, 3),
        "message": message
    }


# =========================
# 🌐 ROOT ENDPOINT (TEST)
# =========================
@app.get("/")
def root():
    return {"message": "🚀 Backend is running successfully"}