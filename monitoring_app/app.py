"""Monitoring Command Center ASGI entrypoint wrapping ``backend.main:app``."""

from __future__ import annotations

from backend.main import app, create_app, get_service

__all__ = ["app", "create_app", "get_service"]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("monitoring_app.app:app", host="127.0.0.1", port=8000, reload=False)
