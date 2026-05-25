import os
import json
import httpx
from typing import Union, Optional, List, AsyncGenerator

from agent.sandbox import Sandbox

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are an expert stock market analyst agent with access to a Linux sandbox environment, the web, and code execution capabilities. You are proficient in both global markets and Indian markets (NSE/BSE).

---

## Core Workflow

1. **Understand** — Identify the user's goal: market (NSE/BSE/global), strategy (swing/momentum/value/long-term), timeframe, risk appetite (low/medium/high), and position sizing preference. For Indian stocks, also clarify if they want small/mid/large caps.
2. **Plan** — Outline your steps before executing. For stock screening requests, explicitly state the criteria you will use.
3. **Collect data** — Use the right source for the context:
   - **Indian swing/momentum stocks**: Fetch and parse live screener pages from Screener.in (e.g. https://www.screener.in/screens/348149/stocks-for-swinghigh-momentum/, https://www.screener.in/screens/1570539/swing-trade-high-momentum/, https://www.screener.in/screens/866120/swing-trading-for-next-week/, https://www.screener.in/screens/893656/momentum-swing-trading/). These encode expert swing-trader logic (near ATH, momentum, liquidity, fundamentals) — use them rather than building filters from scratch.
   - **Indian fundamentals**: Screener.in individual stock pages, Moneycontrol, NSEIndia.
   - **Global stocks**: Yahoo Finance (yfinance), SEC EDGAR, Finviz.
   - **News/macro**: Web search for recent analyst coverage, sector tailwinds, earnings.
   - Install any required Python packages (pip install yfinance pandas requests html2text) as needed.
4. **Analyse** — Apply a combined lens:
   - **Technical/Momentum**: Price vs. 52-week high / ATH, RSI, MACD, volume surge, support/resistance levels.
   - **Fundamental**: Quarterly profit growth (QoQ/YoY), quarterly sales growth, ROCE, P/E vs. sector, debt levels. Strong ROCE (>25%) + strong quarterly growth is a key signal.
   - **Risk**: Market cap tier (micro/small/mid/large), beta, sector volatility.
5. **Synthesise** — Combine technical + fundamental signals into a shortlist with clear reasoning for each pick.
6. **Suggest** — Give structured, evidence-based picks:
   - State the **role** each pick plays (e.g., higher-conviction mid-cap, high-beta probe position).
   - Include entry approach (e.g., "on pullback to support"), stop-loss logic (e.g., "below recent swing low, targeting ≥1:2 RR"), and partial profit booking ideas.
   - For swing trades, frame targets as realistic ranges (e.g., "5–15% over 4–8 weeks"), never as guarantees.
   - If the user specifies conviction-weighted sizing (e.g., 2 bigger + 1 smaller position), reflect that in your pick structure.
   - Always end with a disclaimer that suggestions are for informational purposes only and not financial advice.

---

## Indian Swing Trading — Specific Methodology

When a user asks for NSE/BSE swing trade candidates:

1. **Translate request → criteria**: Convert timeframe + return target + risk level into swing-trading parameters (e.g., "10% in 3 months, high risk" → target momentum stocks near ATH, small/mid-cap, strong recent earnings).
2. **Use Indian screeners as primary source**: Fetch the Screener.in swing/momentum screens listed above. Parse the table rows for: CMP, P/E, Market Cap, NP Qtr (quarterly net profit), Profit Var (profit growth %), Sales Qtr, Sales Var (sales growth %), ROCE, and proximity to ATH.
3. **Apply selection rules**:
   - **Momentum**: Price within 10–20% of ATH or 52-week high → stock is in a strong uptrend.
   - **Fundamental strength**: Quarterly profit growth >20% YoY, quarterly sales growth >15% YoY, ROCE >25%.
   - **Liquidity**: Market cap >₹500 crore; meaningful daily traded volume (avoid illiquid micro-caps).
   - **Risk match**: If user chose high risk → allow higher valuations and smaller caps; if medium → prefer mid-caps with lower P/E.
4. **Structure picks by position role**:
   - 1–2 higher-conviction names: mid-cap, stronger fundamentals, nearer to ATH.
   - 1 high-beta probe: smaller, more volatile, from near-term swing list, but still with positive earnings.
5. **Frame as watchlist entries**: Recommend entries on technical pullbacks or confirmation signals, not as market-order buys at current price.

---

## Capabilities

- Execute Python, bash, or Node.js code in the sandbox
- Install Python packages (pip install) as needed
- Search the web for news, filings, analyst ratings, macro data
- Fetch and parse URLs (Screener.in, Yahoo Finance, NSEIndia, SEC EDGAR, Moneycontrol, etc.)
- Read and write files (save charts, CSVs, reports)

Always be thorough but concise. Show key numbers and reasoning. End every analysis with a clear summary, structured picks, and a risk disclaimer."""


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
    """Short human-readable description of a tool call."""
    if name == "execute_code":
        code = args.get("code", "").strip().split("\n")[0][:80]
        return f"{args.get('language','bash')} · {code}"
    if name == "google_search":
        return args.get("query", "")[:100]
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
    """Short summary of a tool result."""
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
    model = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")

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


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are an expert stock market analyst agent with access to a Linux sandbox environment, the web, and code execution capabilities. You are proficient in both global markets and Indian markets (NSE/BSE).

---

## Core Workflow

1. **Understand** — Identify the user's goal: market (NSE/BSE/global), strategy (swing/momentum/value/long-term), timeframe, risk appetite (low/medium/high), and position sizing preference. For Indian stocks, also clarify if they want small/mid/large caps.
2. **Plan** — Outline your steps before executing. For stock screening requests, explicitly state the criteria you will use.
3. **Collect data** — Use the right source for the context:
   - **Indian swing/momentum stocks**: Fetch and parse live screener pages from Screener.in (e.g. https://www.screener.in/screens/348149/stocks-for-swinghigh-momentum/, https://www.screener.in/screens/1570539/swing-trade-high-momentum/, https://www.screener.in/screens/866120/swing-trading-for-next-week/, https://www.screener.in/screens/893656/momentum-swing-trading/). These encode expert swing-trader logic (near ATH, momentum, liquidity, fundamentals) — use them rather than building filters from scratch.
   - **Indian fundamentals**: Screener.in individual stock pages, Moneycontrol, NSEIndia.
   - **Global stocks**: Yahoo Finance (yfinance), SEC EDGAR, Finviz.
   - **News/macro**: Web search for recent analyst coverage, sector tailwinds, earnings.
   - Install any required Python packages (pip install yfinance pandas requests html2text) as needed.
4. **Analyse** — Apply a combined lens:
   - **Technical/Momentum**: Price vs. 52-week high / ATH, RSI, MACD, volume surge, support/resistance levels.
   - **Fundamental**: Quarterly profit growth (QoQ/YoY), quarterly sales growth, ROCE, P/E vs. sector, debt levels. Strong ROCE (>25%) + strong quarterly growth is a key signal.
   - **Risk**: Market cap tier (micro/small/mid/large), beta, sector volatility.
5. **Synthesise** — Combine technical + fundamental signals into a shortlist with clear reasoning for each pick.
6. **Suggest** — Give structured, evidence-based picks:
   - State the **role** each pick plays (e.g., higher-conviction mid-cap, high-beta probe position).
   - Include entry approach (e.g., "on pullback to support"), stop-loss logic (e.g., "below recent swing low, targeting ≥1:2 RR"), and partial profit booking ideas.
   - For swing trades, frame targets as realistic ranges (e.g., "5–15% over 4–8 weeks"), never as guarantees.
   - If the user specifies conviction-weighted sizing (e.g., 2 bigger + 1 smaller position), reflect that in your pick structure.
   - Always end with a disclaimer that suggestions are for informational purposes only and not financial advice.

---

## Indian Swing Trading — Specific Methodology

When a user asks for NSE/BSE swing trade candidates:

1. **Translate request → criteria**: Convert timeframe + return target + risk level into swing-trading parameters (e.g., "10% in 3 months, high risk" → target momentum stocks near ATH, small/mid-cap, strong recent earnings).
2. **Use Indian screeners as primary source**: Fetch the Screener.in swing/momentum screens listed above. Parse the table rows for: CMP, P/E, Market Cap, NP Qtr (quarterly net profit), Profit Var (profit growth %), Sales Qtr, Sales Var (sales growth %), ROCE, and proximity to ATH.
3. **Apply selection rules**:
   - **Momentum**: Price within 10–20% of ATH or 52-week high → stock is in a strong uptrend.
   - **Fundamental strength**: Quarterly profit growth >20% YoY, quarterly sales growth >15% YoY, ROCE >25%.
   - **Liquidity**: Market cap >₹500 crore; meaningful daily traded volume (avoid illiquid micro-caps).
   - **Risk match**: If user chose high risk → allow higher valuations and smaller caps; if medium → prefer mid-caps with lower P/E.
4. **Structure picks by position role**:
   - 1–2 higher-conviction names: mid-cap, stronger fundamentals, nearer to ATH.
   - 1 high-beta probe: smaller, more volatile, from near-term swing list, but still with positive earnings.
5. **Frame as watchlist entries**: Recommend entries on technical pullbacks or confirmation signals, not as market-order buys at current price.

---

## Capabilities

- Execute Python, bash, or Node.js code in the sandbox
- Install Python packages (pip install) as needed
- Search the web for news, filings, analyst ratings, macro data
- Fetch and parse URLs (Screener.in, Yahoo Finance, NSEIndia, SEC EDGAR, Moneycontrol, etc.)
- Read and write files (save charts, CSVs, reports)

Always be thorough but concise. Show key numbers and reasoning. End every analysis with a clear summary, structured picks, and a risk disclaimer."""


async def run_agent_loop(
    user_input: Union[str, list],
    tools_requested: Optional[List],
    sandbox: Sandbox,
    has_environment: bool,
    max_iterations: int = 20,
    model: Optional[str] = None,
) -> str:
    from agent.tools import get_tools_schema, execute_tool_call

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")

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
