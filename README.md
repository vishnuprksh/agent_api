# Agent API

A self-hosted AI agent API service equivalent to the Antigravity Agent. Powered by OpenRouter.

## Endpoint

```
POST /v1beta/interactions
```

### Request body

```json
{
  "agent": "agent",
  "input": "Read Hacker News and summarize the top 5 stories.",
  "environment": "remote"
}
```

`input` can also be an array of multimodal parts:

```json
{
  "input": [
    {"type": "text", "text": "Analyze this image."},
    {"type": "image", "data": "<base64>", "mime_type": "image/png"}
  ],
  "environment": "remote"
}
```

### Response

```json
{
  "id": "interaction_abc123",
  "output_text": "Here are the top 5 stories...",
  "environment_id": "env_xyz"
}
```

Pass `environment_id` back as `environment` in the next call to reuse the same sandbox (multi-turn).

## Tools

| Tool | Enabled by default | Enabled via `environment` |
|---|---|---|
| `code_execution` | ✓ | — |
| `google_search` | ✓ | — |
| `url_context` | ✓ | — |
| Filesystem (`read_file`, `write_file`, `list_files`, `edit_file`, `search_files`) | — | ✓ |

Restrict tools via the `tools` array:

```json
{
  "input": "Search for AI papers.",
  "tools": [{"type": "google_search"}, {"type": "url_context"}]
}
```

## Setup (Hostinger VPS)

```bash
# 1. Clone and enter repo
git clone <repo-url> agent_api && cd agent_api

# 2. Copy env and set your API key
cp .env.example .env
nano .env

# 3. Install Python 3.11+ and Node.js
sudo apt update && sudo apt install -y python3 python3-pip nodejs

# 4. Start
chmod +x start.sh
./start.sh
```

The API runs on port `8000` by default. Point nginx/caddy at it for HTTPS.

## Docker

```bash
docker build -t agent-api .
docker run -p 8000:8000 --env-file .env agent-api
```
