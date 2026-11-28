# SPDX-License-Identifier: Apache-2.0
"""Admin endpoint that reloads the MCP config without a server restart."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin.auth import require_admin
from omlx.admin.routes import router
from omlx.mcp.config import CONFIG_ENV_VAR
from omlx.server import ServerState


@pytest.fixture
def client(tmp_path, monkeypatch):
    # The search path would find this file; reload must not.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    (tmp_path / "mcp.json").write_text(json.dumps({"servers": {}}))
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    return TestClient(app)


def _manager():
    manager = MagicMock(spec=["reload_config"])
    manager.reload_config = AsyncMock(return_value={"servers": ["fs"], "connected": 1})
    return manager


def test_reload_reads_the_config_file_the_server_started_with(client, tmp_path):
    startup = tmp_path / "startup.json"
    startup.write_text(
        json.dumps({"servers": {"fs": {"transport": "stdio", "command": "x"}}})
    )
    manager = _manager()
    state = ServerState(mcp_manager=manager, mcp_config_path=str(startup))

    with patch("omlx.server._server_state", state):
        resp = client.post("/admin/api/mcp/reload")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "servers": ["fs"], "connected": 1}
    assert list(manager.reload_config.await_args.args[0].servers) == ["fs"]


def test_missing_config_file_returns_400_and_keeps_servers(client, tmp_path):
    manager = _manager()
    state = ServerState(
        mcp_manager=manager, mcp_config_path=str(tmp_path / "moved.json")
    )

    with patch("omlx.server._server_state", state):
        resp = client.post("/admin/api/mcp/reload")

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith(
        "Invalid MCP config: MCP config file not found"
    )
    manager.reload_config.assert_not_awaited()
