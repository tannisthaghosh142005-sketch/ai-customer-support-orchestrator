from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class ChatRequest(BaseModel):
    query: str = Field(..., example="Where is my order #1234?")
    session_id: str = Field(..., example="sess_001")
    metadata: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    answer: str
    status: str = "success"
    session_id: str
    intermediate_steps: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
