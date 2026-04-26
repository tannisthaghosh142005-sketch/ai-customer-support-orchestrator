from fastapi import APIRouter, HTTPException
from src.api.models import ChatRequest, ChatResponse
import uuid

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Handle incoming chat requests by orchestrating between agents.
    For now, returns a mock response to verify the API layer.
    """
    try:
        # Mocking the orchestration logic
        mock_answer = f"I've received your query about: '{request.query}'. This is a mock response from the Orchestrator."
        
        return ChatResponse(
            answer=mock_answer,
            session_id=request.session_id,
            status="success",
            intermediate_steps=["Query received", "Routing (Mock)", "Planning (Mock)", "Execution (Mock)"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
