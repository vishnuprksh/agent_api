import uuid
from fastapi import APIRouter, HTTPException, Header
from typing import Optional
from .models import InteractionRequest, InteractionResponse
from agent.loop import run_agent_loop
from agent.sandbox import Sandbox

router = APIRouter()


@router.post("/interactions", response_model=InteractionResponse)
async def create_interaction(
    request: InteractionRequest,
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    try:
        env = request.environment
        if isinstance(env, str) and env not in ("remote", ""):
            sandbox = Sandbox(env_id=env)
        else:
            sandbox = Sandbox()

        has_environment = env is not None

        output = await run_agent_loop(
            user_input=request.input,
            tools_requested=request.tools,
            sandbox=sandbox,
            has_environment=has_environment,
        )

        return InteractionResponse(
            id=f"interaction_{uuid.uuid4().hex[:12]}",
            output_text=output,
            environment_id=sandbox.env_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
