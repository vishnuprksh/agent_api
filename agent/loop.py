import os
import json
import httpx
from typing import Union, Optional, List

from agent.sandbox import Sandbox

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are a powerful AI agent with access to a Linux sandbox environment. You can:
- Execute code in bash, Python, and Node.js
- Read, write, edit, and search files in the sandbox
- Search the web for information
- Fetch and read web pages

Complete tasks autonomously by planning, executing tools, observing results, and iterating until done.
Always be efficient. After finishing, summarize what was accomplished."""


async def run_agent_loop(
    user_input: Union[str, list],
    tools_requested: Optional[List],
    sandbox: Sandbox,
    has_environment: bool,
    max_iterations: int = 20,
) -> str:
    from agent.tools import get_tools_schema, execute_tool_call

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable not set")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Build user message content
    if isinstance(user_input, str):
        user_content = user_input
    else:
        user_content = []
        for part in user_input:
            if hasattr(part, "type"):
                ptype = part.type
                if ptype == "text":
                    user_content.append({"type": "text", "text": part.text})
                elif ptype == "image":
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{part.mime_type};base64,{part.data}"
                        },
                    })
            elif isinstance(part, dict):
                if part.get("type") == "text":
                    user_content.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image":
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{part['mime_type']};base64,{part['data']}"
                        },
                    })

    messages.append({"role": "user", "content": user_content})

    tools = get_tools_schema(tools_requested=tools_requested, has_environment=has_environment)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://agent-api.local",
        "X-Title": "Agent API",
    }

    async with httpx.AsyncClient(timeout=180.0) as client:
        for iteration in range(max_iterations):
            payload: dict = {"model": model, "messages": messages}

            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            response = await client.post(OPENROUTER_URL, headers=headers, json=payload)

            if response.status_code != 200:
                raise RuntimeError(
                    f"OpenRouter error {response.status_code}: {response.text[:500]}"
                )

            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            messages.append(message)

            finish_reason = choice.get("finish_reason", "stop")
            tool_calls = message.get("tool_calls") or []

            if finish_reason == "tool_calls" or tool_calls:
                for tc in tool_calls:
                    result = await execute_tool_call(tc, sandbox)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    })
            else:
                return message.get("content") or ""

    return "Task completed (max iterations reached)."
