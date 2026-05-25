import uuid
import json
from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import StreamingResponse
from typing import Optional
from .models import InteractionRequest, InteractionResponse
from agent.loop import run_agent_loop, stream_agent_loop
from agent.sandbox import Sandbox

router = APIRouter()


def _make_sandbox(request: InteractionRequest):
    env = request.environment
    if isinstance(env, str) and env not in ("remote", ""):
        return Sandbox(env_id=env), True
    return Sandbox(), env is not None


@router.post("/interactions", response_model=InteractionResponse)
async def create_interaction(
    request: InteractionRequest,
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    try:
        sandbox, has_environment = _make_sandbox(request)
        output = await run_agent_loop(
            user_input=request.input,
            tools_requested=request.tools,
            sandbox=sandbox,
            has_environment=has_environment,
            model=request.model,
        )
        return InteractionResponse(
            id=f"interaction_{uuid.uuid4().hex[:12]}",
            output_text=output,
            environment_id=sandbox.env_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/interactions/stream")
async def stream_interaction(request: InteractionRequest):
    sandbox, has_environment = _make_sandbox(request)

    async def event_generator():
        async for event in stream_agent_loop(
            user_input=request.input,
            tools_requested=request.tools,
            sandbox=sandbox,
            has_environment=has_environment,
            model=request.model,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
