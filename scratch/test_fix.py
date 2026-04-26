import requests

url = "http://127.0.0.1:8000/chat"
payload = {"query": "Where is my order?"}
try:
    response = requests.post(url, json=payload, timeout=10)
    print(f"Status: {response.status_code}")
    print(f"Content: '{response.text}'")
except Exception as e:
    print(f"Error: {e}")
