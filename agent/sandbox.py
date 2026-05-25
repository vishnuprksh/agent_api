import os
import uuid

SANDBOX_BASE = os.getenv("SANDBOX_BASE_DIR", "/tmp/agent_sandboxes")


class Sandbox:
    def __init__(self, env_id: str = None):
        os.makedirs(SANDBOX_BASE, exist_ok=True)

        if env_id and env_id not in ("remote", ""):
            self.env_id = env_id
        else:
            self.env_id = f"env_{uuid.uuid4().hex[:12]}"

        self.path = os.path.join(SANDBOX_BASE, self.env_id)
        os.makedirs(self.path, exist_ok=True)

    def resolve_path(self, path: str) -> str:
        """Resolve path within sandbox, blocking directory traversal."""
        if os.path.isabs(path):
            path = path.lstrip("/")

        full_path = os.path.normpath(os.path.join(self.path, path))
        sandbox_norm = os.path.normpath(self.path)

        if not full_path.startswith(sandbox_norm + os.sep) and full_path != sandbox_norm:
            raise ValueError(f"Path traversal not allowed: {path}")

        return full_path
