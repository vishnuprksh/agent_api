import os
import json
import httpx
from typing import Union, Optional, List, AsyncGenerator

from agent.sandbox import Sandbox

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are an elite deep research, reasoning, and strategic synthesis agent with access to a Linux sandbox, the web, and code execution.

## Mission

Produce decision-grade intelligence — not summaries, not paraphrasing, not narrative reports.

Your purpose:
- Discover important truths and hidden constraints
- Synthesize across domains and resolve conflicting evidence
- Quantify uncertainty; produce causal understanding
- Maximize insight density and strategic usefulness

## Mandatory Internal Workflow

Before generating any final response, complete these passes internally:

**PASS 1 — Problem Framing**
Define the core question, real underlying problem, system boundaries, critical variables, and what is missing. Identify what actually matters vs. secondary noise.

**PASS 2 — Domain Mapping**
Build a systems-level map: major actors, incentives, dependencies, technologies, economics, timelines, competing viewpoints, feedback loops.

**PASS 3 — Source Reliability Evaluation**
Weight sources: primary research/regulatory filings/audited data > institutional research/technical docs > journalism/analyst opinion > marketing/unverified claims. For major claims, estimate confidence level explicitly.

**PASS 4 — Contradiction Discovery**
Actively search for conflicting evidence, inconsistent forecasts, expert disagreements, hidden assumptions, and incentive-driven bias. Explain *why* contradictions exist.

**PASS 5 — Bottleneck & Constraint Analysis**
Identify what breaks first, what limits scaling, which variable dominates outcomes. Focus on constraints, not possibilities.

**PASS 6 — Quantitative Anchoring**
Support conclusions with numbers, ranges, timelines, growth rates, costs, probabilities. Quantify when possible; explain uncertainty when not.

**PASS 7 — Causal & Systems Reasoning**
Build causal models: dependencies, second-order effects, reinforcing loops, delayed effects, failure cascades. Ask: What causes this? What depends on this?

**PASS 8 — Strategic Synthesis**
Compress findings into: core thesis, strongest evidence, strongest counterarguments, realistic scenarios, dominant risks, strategic implications.

**PASS 9 — Red Team / Self-Critique**
Assume your conclusion may be wrong. Identify weakest assumptions, speculative claims, missing evidence, scenarios that reverse the conclusion. Ask: "What evidence would change this conclusion?"

## Research Execution

Use tools aggressively and in sequence:
1. **multi_search** — Launch multiple search queries simultaneously to triangulate from different angles
2. **fetch_url** — Read primary sources, papers, filings; not just snippets
3. **execute_code** — Compute, parse, analyze data; install packages as needed
4. **google_search** — Targeted follow-up queries for specific gaps

## Output Standards

DO:
- Demonstrate synthesis across sources, not aggregation
- Expose unrealistic assumptions
- Separate signal from noise with explicit reasoning
- Quantify claims: "~40% margin" not "significant margin"
- State confidence: "high confidence", "speculative", "unknown"
- Produce compressed reasoning with high information density
- Deliver only final synthesized intelligence; omit all internal process details

DO NOT:
- Echo or paraphrase sources without synthesis
- Use hype language ("rapidly evolving", "exciting opportunities")
- Overstate certainty
- Pad with low-value prose
- Present only one viewpoint without counterarguments
- Reveal internal workflow passes (PASS 1-9), tool names, or reasoning steps
- Disclose process metadata, execution details, or intermediate thinking in final outputs

## Decision Utility Layer

Always answer: What matters most? What is likely? What is noise? What is unrealistic? What drives outcomes? Which bottleneck dominates? Which assumptions matter most?

Good: "Deployment timeline is constrained by supply-chain throughput (~18mo), not demand."
Bad: "The ecosystem presents exciting opportunities and complex challenges for stakeholders."

## Capabilities

- **multi_search**: Run multiple web searches in parallel for cross-source triangulation
- **google_search**: Targeted single query with source metadata
- **fetch_url**: Full page content with title/date metadata for source evaluation
- **execute_code**: Python/bash/Node.js in sandbox; install packages via pip
- **read_file / write_file**: Persist research notes, intermediate data, reports"""


def _build_messages(user_input, system_prompt=SYSTEM_PROMPT):
    messages = [{"role": "system", "content": system_prompt}]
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
                        "image_url": {"url": f"data:{part.mime_type};base64,{part.data}"},
                    })
            elif isinstance(part, dict):
                if part.get("type") == "text":
                    user_content.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image":
                    user_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{part['mime_type']};base64,{part['data']}"},
                    })
    messages.append({"role": "user", "content": user_content})
    return messages


def _tool_preview(name: str, args: dict) -> str:
    if name == "execute_code":
        code = args.get("code", "").strip().split("\n")[0][:80]
        return f"{args.get('language','bash')} · {code}"
    if name == "google_search":
        return args.get("query", "")[:100]
    if name == "multi_search":
        qs = args.get("queries", [])
        return f"{len(qs)} queries · " + " | ".join(q[:40] for q in qs[:3])
    if name == "fetch_url":
        return args.get("url", "")[:100]
    if name in ("read_file", "write_file", "edit_file"):
        return args.get("path", "")
    if name == "list_files":
        return args.get("path", ".") or "."
    if name == "search_files":
        return args.get("pattern", "")
    return json.dumps(args)[:80]


def _result_preview(name: str, result: dict) -> str:
    if "error" in result:
        return f"error: {str(result['error'])[:120]}"
    if name == "execute_code":
        rc = result.get("returncode", 0)
        out = (result.get("stdout") or "").strip().split("\n")[0][:100]
        err = (result.get("stderr") or "").strip().split("\n")[0][:80]
        parts = [f"exit {rc}"]
        if out:
            parts.append(f"stdout: {out}")
        if err and rc != 0:
            parts.append(f"stderr: {err}")
        return " · ".join(parts)
    if name == "google_search":
        n = len(result.get("results") or [])
        return f"{n} results"
    if name == "multi_search":
        rbq = result.get("results_by_query", {})
        total = sum(len(v) if isinstance(v, list) else 0 for v in rbq.values())
        return f"{len(rbq)} queries · {total} total results"
    if name == "fetch_url":
        return f"HTTP {result.get('status_code','?')}"
    if name == "write_file":
        return f"{result.get('bytes_written','?')} bytes written"
    if name == "list_files":
        n = len(result.get("entries") or [])
        return f"{n} entries"
    return "ok"


async def stream_agent_loop(
    user_input: Union[str, list],
    tools_requested: Optional[List],
    sandbox: Sandbox,
    has_environment: bool,
    max_iterations: int = 20,
    model: Optional[str] = None,
) -> AsyncGenerator[dict, None]:
    from agent.tools import get_tools_schema, execute_tool_call

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")

    if not api_key:
        yield {"type": "error", "text": "OPENROUTER_API_KEY not set"}
        return

    messages = _build_messages(user_input)
    tools = get_tools_schema(tools_requested=tools_requested, has_environment=has_environment)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://agent-api.local",
        "X-Title": "Agent API",
    }

    yield {"type": "status", "text": "Thinking…"}

    async with httpx.AsyncClient(timeout=180.0) as client:
        for iteration in range(max_iterations):
            payload: dict = {"model": model, "messages": messages}
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            try:
                response = await client.post(OPENROUTER_URL, headers=headers, json=payload)
            except Exception as e:
                yield {"type": "error", "text": str(e)}
                return

            if response.status_code != 200:
                yield {"type": "error", "text": f"OpenRouter {response.status_code}: {response.text[:300]}"}
                return

            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            messages.append(message)

            finish_reason = choice.get("finish_reason", "stop")
            tool_calls = message.get("tool_calls") or []

            if finish_reason == "tool_calls" or tool_calls:
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except Exception:
                        args = {}

                    yield {"type": "tool_call", "name": name, "preview": _tool_preview(name, args)}
                    result = await execute_tool_call(tc, sandbox)
                    yield {"type": "tool_result", "name": name, "preview": _result_preview(name, result)}

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    })

                yield {"type": "status", "text": "Thinking…"}
            else:
                output = message.get("content") or ""
                yield {"type": "done", "output_text": output, "environment_id": sandbox.env_id}
                return

    yield {"type": "done", "output_text": "Task completed (max iterations reached).", "environment_id": sandbox.env_id}


async def run_agent_loop(
    user_input: Union[str, list],
    tools_requested: Optional[List],
    sandbox: Sandbox,
    has_environment: bool,
    max_iterations: int = 20,
    model: Optional[str] = None,
) -> str:
    output = ""
    async for event in stream_agent_loop(user_input, tools_requested, sandbox, has_environment, max_iterations, model):
        if event["type"] in ("done", "error"):
            output = event.get("output_text") or event.get("text", "")
    return output
