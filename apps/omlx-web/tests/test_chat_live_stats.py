# SPDX-License-Identifier: Apache-2.0
"""Exercise the chat page's live generation stats polling."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CHAT_TEMPLATE = Path(__file__).parents[1] / "omlx_web" / "templates" / "chat.html"

METHODS = [
    "fetchStats",
    "anyChatStreaming",
    "claimStatsRequests",
    "findModelStatsEntry",
    "resolveStreamModelId",
    "getClaimedRequestStats",
    "computeLiveFooterStats",
    "emptyStats",
    "rememberContextTokens",
]


def test_live_stats_poll_reads_the_activity_endpoint():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise Chat JavaScript")
    source = CHAT_TEMPLATE.read_text()
    methods = [
        re.search(
            r"^( +)(?:async )?" + name + r"\(.*?\) \{.*?^\1\},",
            source,
            re.M | re.S,
        ).group()
        for name in METHODS
    ]
    script = (
        """
const requested = [];
const payload = {active_models: {models: [{
    id: 'model', is_loading: false, prefilling: [],
    generating: [{request_id: 'r1', generated_tokens: 10,
                  tokens_per_second: 42, prompt_tokens: 100}],
}]}};
const fetch = async url => {
    requested.push(url);
    return {ok: true, json: async () => payload};
};
const app = {"""
        + "\n".join(methods)
        + """};
app.chatSessions = {chat_1: {model: 'model'}};
app.streamSessions = {chat_1: {isStreaming: true}};
app.currentChatId = 'chat_1';
app.getChatSession = id => app.chatSessions[id] || null;
app.getStreamSession = id => app.streamSessions[id] || null;
app.resolveGatewayModelId = model => model;
(async () => {
    await app.fetchStats();
    process.stdout.write(JSON.stringify({
        requested,
        stats: app.recentStats,
        contextTokens: app.chatSessions.chat_1.contextTokens,
    }));
})();
"""
    )

    result = json.loads(subprocess.check_output([node, "-e", script], text=True))

    assert result == {
        "requested": ["/admin/api/activity"],
        "stats": {
            "avg_prefill_tps": 0,
            "avg_generation_tps": 42,
            "thinking_time": 0,
            "total_time": 0,
            "prompt_tokens": 100,
            "thinking_tokens": 0,
            "total_tokens": 10,
        },
        "contextTokens": 110,
    }
    assert "/admin/api/stats" not in source
