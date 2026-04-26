import time
import re
from src.db.fake_db import create_session, get_session, set_email, set_order, ORDERS

class ConversationEngine:

    def handle(self, session_id, query, intent):

        create_session(session_id)
        session = get_session(session_id)
        q = query.lower()

        # =========================
        # 🔐 ACCOUNT FLOW
        # =========================
        if intent == "account":

            if session["email"] is None:
                return {
                    "message": "🔐 Sorry for the inconvenience, ma'am. We’ll help you with your login issue.\n\nCould you kindly share your registered email ID?",
                    "expecting": "email"
                }

            else:
                return {
                    "message": f"✅ Thank you, ma'am. We are checking your account linked to {session['email']}.\n\nPlease reset your password using the link sent to your email.",
                    "done": True
                }

        # =========================
        # 📦 ORDER FLOW
        # =========================
        if intent == "order":

            if "track" not in q and session["order_id"] is None:
                return {
                    "message": "📦 I understand you'd like to check your order.\n\nWould you like to:\n1️⃣ Track your order\n2️⃣ Report delay\n\nPlease type 'track order' to proceed."
                }

            if session["order_id"] is None:
                return {
                    "message": "📍 Sure, ma'am. Please provide your Order ID (e.g., ORD123).",
                    "expecting": "order_id"
                }

            else:
                order = ORDERS.get(session["order_id"], None)

                if not order:
                    return {
                        "message": "❌ Invalid Order ID. Please check and try again."
                    }

                # simulate delay (real feel)
                time.sleep(2)

                return {
                    "message": f"🚚 Your order ({session['order_id']}) is currently *{order['status']}*.\n\n📅 Expected delivery: {order['eta']}",
                    "done": True
                }

        # =========================
        # 💳 BILLING FLOW
        # =========================
        if intent == "billing":
            return {
                "message": "💳 Sorry for the inconvenience, ma'am.\n\nYour billing issue has been recorded.\n\n💰 Refund will be processed within 5–7 business days.",
                "done": True
            }

        # =========================
        # ⚙️ TECH FLOW
        # =========================
        if intent == "technical":
            return {
                "message": "⚙️ We’re sorry for the inconvenience.\n\nPlease try:\n- Restarting the app\n- Clearing cache\n\nIf the issue persists, our support team will contact you.",
                "done": True
            }

        return {
            "message": "🙂 Could you please provide more details?"
        }

    # =========================
    # 🔄 HANDLE INPUT FIELDS
    # =========================
    def handle_followup(self, session_id, query):
        session = get_session(session_id)

        # email detection
        if session.get("email") is None and "@" in query:
            set_email(session_id, query)
            return True

        # order id detection
        if re.match(r"ord\d+", query.lower()):
            set_order(session_id, query.upper())
            return True

        return False