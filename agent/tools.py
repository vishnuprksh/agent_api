import os
import json
import glob
import subprocess
from typing import Any, Dict, List, Optional

import httpx

try:
    from ddgs import DDGS
    HAS_DDG = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        HAS_DDG = True
    except ImportError:
        HAS_DDG = False

try:
    import html2text as _html2text
    HAS_HTML2TEXT = True
except ImportError:
    HAS_HTML2TEXT = False

from agent.sandbox import Sandbox

# ---------------------------------------------------------------------------
# Tool definitions (OpenAI function-calling schema)
# ---------------------------------------------------------------------------

_BASE_TOOLS = {
    "code_execution": {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute code in the sandbox. Supports bash, python, and node.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Code to execute"},
                    "language": {
                        "type": "string",
                        "enum": ["bash", "python", "node"],
                        "description": "Language / runtime",
                    },
                },
                "required": ["code", "language"],
            },
        },
    },
    "google_search": {
        "type": "function",
        "function": {
            "name": "google_search",
            "description": "Search the web for information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    "url_context": {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and read the content of a web page. Returns title, date, and content for source reliability assessment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
    "multi_search": {
        "type": "function",
        "function": {
            "name": "multi_search",
            "description": (
                "Run multiple web search queries in parallel to triangulate a topic from different angles. "
                "Use this to gather cross-source evidence, find contradictions, and avoid single-source bias. "
                "Returns results grouped by query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of search queries (max 6). Each should target a different angle, source type, or sub-question.",
                    },
                    "max_results_per_query": {
                        "type": "integer",
                        "default": 4,
                        "description": "Results per query (1-8).",
                    },
                },
                "required": ["queries"],
            },
        },
    },
}

_FILESYSTEM_TOOLS = {
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or create a file in the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    "list_files": {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories in the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                },
            },
        },
    },
    "edit_file": {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file by replacing specific content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_content": {"type": "string"},
                    "new_content": {"type": "string"},
                },
                "required": ["path", "old_content", "new_content"],
            },
        },
    },
    "search_files": {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for files by name pattern or by text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "directory": {"type": "string", "default": "."},
                    "search_content": {
                        "type": "boolean",
                        "description": "If true, search file contents; else search filenames.",
                        "default": False,
                    },
                },
                "required": ["pattern"],
            },
        },
    },
}


def get_tools_schema(tools_requested: Optional[List], has_environment: bool) -> List[Dict]:
    if tools_requested is not None:
        selected = {}
        for t in tools_requested:
            key = t.type if hasattr(t, "type") else t.get("type", "")
            if key in _BASE_TOOLS:
                selected[key] = _BASE_TOOLS[key]
    else:
        selected = dict(_BASE_TOOLS)

    if has_environment:
        selected.update(_FILESYSTEM_TOOLS)

    return list(selected.values())


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _execute_code(code: str, language: str, cwd: str, timeout: int = 60) -> Dict:
    cmd_map = {
        "bash": ["bash", "-c", code],
        "python": ["python3", "-c", code],
        "node": ["node", "-e", code],
    }
    cmd = cmd_map.get(language, ["bash", "-c", code])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env={**os.environ, "HOME": cwd},
        )
        return {
            "stdout": result.stdout[:10000],
            "stderr": result.stderr[:5000],
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"error": f"Timed out after {timeout}s", "returncode": -1}
    except Exception as e:
        return {"error": str(e), "returncode": -1}


def _web_search(query: str, max_results: int = 5) -> Dict:
    if not HAS_DDG:
        return {"error": "duckduckgo-search not installed."}
    try:
        results = list(DDGS().text(query, max_results=max_results))
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


async def _fetch_url(url: str) -> Dict:
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 AgentAPI/1.0"})

        raw_html = resp.text
        title = ""
        date_hint = ""

        # Extract title
        import re as _re
        title_match = _re.search(r"<title[^>]*>([^<]+)</title>", raw_html, _re.IGNORECASE)
        if title_match:
            title = title_match.group(1).strip()

        # Extract date hints from meta tags
        for pattern in [
            r'<meta[^>]+(?:published_time|article:published|datePublished)[^>]+content="([^"]+)"',
            r'<meta[^>]+content="([^"]+)"[^>]+(?:published_time|article:published|datePublished)',
            r'"datePublished"\s*:\s*"([^"]+)"',
        ]:
            m = _re.search(pattern, raw_html, _re.IGNORECASE)
            if m:
                date_hint = m.group(1)[:20]
                break

        if HAS_HTML2TEXT:
            h = _html2text.HTML2Text()
            h.ignore_links = False
            h.body_width = 0
            content = h.handle(raw_html)
        else:
            content = raw_html

        result: Dict = {
            "url": str(resp.url),
            "status_code": resp.status_code,
            "content": content[:15000],
        }
        if title:
            result["title"] = title
        if date_hint:
            result["date"] = date_hint
        return result
    except Exception as e:
        return {"error": str(e)}


async def _multi_search(queries: List[str], max_results_per_query: int = 4) -> Dict:
    if not HAS_DDG:
        return {"error": "duckduckgo-search not installed."}
    queries = queries[:6]
    max_results_per_query = max(1, min(8, max_results_per_query))
    results_by_query: Dict[str, Any] = {}
    for query in queries:
        try:
            hits = list(DDGS().text(query, max_results=max_results_per_query))
            results_by_query[query] = hits
        except Exception as e:
            results_by_query[query] = {"error": str(e)}
    return {"results_by_query": results_by_query}


def _read_file(path: str, sandbox: Sandbox) -> Dict:
    try:
        full = sandbox.resolve_path(path)
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return {"content": content[:50000], "path": path}
    except Exception as e:
        return {"error": str(e)}


def _write_file(path: str, content: str, sandbox: Sandbox) -> Dict:
    try:
        full = sandbox.resolve_path(path)
        os.makedirs(os.path.dirname(full) or sandbox.path, exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return {"success": True, "path": path, "bytes_written": len(content)}
    except Exception as e:
        return {"error": str(e)}


def _list_files(path: str, sandbox: Sandbox) -> Dict:
    try:
        full = sandbox.resolve_path(path)
        entries = []
        for entry in sorted(os.scandir(full), key=lambda e: (not e.is_dir(), e.name)):
            entries.append({
                "name": entry.name,
                "type": "directory" if entry.is_dir() else "file",
                "size": entry.stat().st_size if entry.is_file() else None,
            })
        return {"entries": entries, "path": path}
    except Exception as e:
        return {"error": str(e)}


def _edit_file(path: str, old_content: str, new_content: str, sandbox: Sandbox) -> Dict:
    try:
        full = sandbox.resolve_path(path)
        with open(full, "r", encoding="utf-8") as f:
            text = f.read()
        if old_content not in text:
            return {"error": "old_content not found in file"}
        with open(full, "w", encoding="utf-8") as f:
            f.write(text.replace(old_content, new_content, 1))
        return {"success": True, "path": path}
    except Exception as e:
        return {"error": str(e)}


def _search_files(pattern: str, directory: str, search_content: bool, sandbox: Sandbox) -> Dict:
    try:
        full_dir = sandbox.resolve_path(directory)
        if search_content:
            matches = []
            for root, _, files in os.walk(full_dir):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                            if pattern.lower() in f.read().lower():
                                matches.append(os.path.relpath(fpath, sandbox.path))
                    except Exception:
                        pass
            return {"matches": matches[:50]}
        else:
            raw = glob.glob(os.path.join(full_dir, "**", pattern), recursive=True)
            return {"matches": [os.path.relpath(m, sandbox.path) for m in raw[:50]]}
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

async def execute_tool_call(tool_call: Dict, sandbox: Sandbox) -> Any:
    name = tool_call["function"]["name"]
    try:
        args = json.loads(tool_call["function"]["arguments"])
    except (json.JSONDecodeError, KeyError):
        return {"error": "Invalid tool arguments"}

    if name == "execute_code":
        return _execute_code(args["code"], args.get("language", "bash"), sandbox.path)
    elif name == "google_search":
        return _web_search(args["query"], args.get("max_results", 5))
    elif name == "fetch_url":
        return await _fetch_url(args["url"])
    elif name == "multi_search":
        return await _multi_search(args["queries"], args.get("max_results_per_query", 4))
    elif name == "read_file":
        return _read_file(args["path"], sandbox)
    elif name == "write_file":
        return _write_file(args["path"], args["content"], sandbox)
    elif name == "list_files":
        return _list_files(args.get("path", "."), sandbox)
    elif name == "edit_file":
        return _edit_file(args["path"], args["old_content"], args["new_content"], sandbox)
    elif name == "search_files":
        return _search_files(
            args["pattern"],
            args.get("directory", "."),
            args.get("search_content", False),
            sandbox,
        )
    else:
        return {"error": f"Unknown tool: {name}"}
