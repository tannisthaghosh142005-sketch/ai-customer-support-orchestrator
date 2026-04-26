from src.db.fake_db import ORDERS

class OrderSystem:

    def track_order(self, order_id):
        order = ORDERS.get(order_id)

        if not order:
            return "❌ Invalid Order ID"

        return f"""
📦 Order ID: {order_id}
📍 Location: {order['city']}
🚚 Status: {order['status']}
📅 ETA: {order['eta']}
"""