import random
from datetime import datetime, timedelta

# =========================
# 📦 REALISTIC ORDER DATABASE
# =========================
ORDERS = {
    "ORD101": {"user": "tannistha@gmail.com", "status": "in transit", "eta": "2 days", "city": "Kolkata"},
    "ORD102": {"user": "rahul@gmail.com", "status": "delivered", "eta": "completed", "city": "Delhi"},
    "ORD103": {"user": "priya@gmail.com", "status": "out for delivery", "eta": "today", "city": "Mumbai"},
    "ORD104": {"user": "amit@gmail.com", "status": "cancelled", "eta": "N/A", "city": "Bangalore"},
    "ORD105": {"user": "neha@gmail.com", "status": "in transit", "eta": "3 days", "city": "Chennai"},
    "ORD106": {"user": "rohit@gmail.com", "status": "delayed", "eta": "5 days", "city": "Hyderabad"},
    "ORD107": {"user": "simran@gmail.com", "status": "delivered", "eta": "completed", "city": "Pune"},
    "ORD108": {"user": "arjun@gmail.com", "status": "out for delivery", "eta": "today", "city": "Jaipur"},
    "ORD109": {"user": "kiran@gmail.com", "status": "in transit", "eta": "4 days", "city": "Lucknow"},
    "ORD110": {"user": "meera@gmail.com", "status": "processing", "eta": "2 days", "city": "Ahmedabad"},
}

# =========================
# 👤 SESSION STORAGE
# =========================
SESSIONS = {}

def create_session(session_id):
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {"email": None, "order_id": None}

def set_email(session_id, email):
    SESSIONS[session_id]["email"] = email

def set_order(session_id, order_id):
    SESSIONS[session_id]["order_id"] = order_id

def get_session(session_id):
    return SESSIONS.get(session_id, {})