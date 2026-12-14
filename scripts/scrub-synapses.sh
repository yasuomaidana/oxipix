#!/usr/bin/env bash
# `dendrite soma prepare` regenerates the synapse member lists and MCP entries, which name private
# repositories. Run this after it: it keeps them out of tracked files (the lists live in the git-ignored
# AGENTS.local.md). Idempotent; no repository name appears here.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
python3 - <<'PY'
import json, os
if os.path.exists("AGENTS.md"):
    s = open("AGENTS.md").read()
    if "## Synapses" in s:
        i = s.index("## Synapses"); j = s.find("\n## ", i + 3); tail = s[j + 1:] if j >= 0 else ""
        s = s[:i] + """## Synapses
This project belongs to one or more synapses (groups of repositories it depends on or is used by). The member lists name private repositories, so they are **not** tracked: they live in the git-ignored `AGENTS.local.md` (loaded through `CLAUDE.local.md`), and `dendrite synapse inspect <id>` prints them from the local manifests. Never write a peer's name into a tracked file, a commit message, a PR or an issue; `scripts/check-private-refs.sh` enforces it.

Ask a peer for a feature instead of editing its code: file a ticket in its Plane project with `dendrite chronos request <peer-alias> --name "..." --desc "goal and acceptance criteria" [--synapse <id>] [--from <TICKET>]`. A peer that is in several synapses with this project needs `--synapse`; the peer works through them with `dendrite chronos next --synapse <id>`.
""" + ("\n" + tail if tail else "")
        open("AGENTS.md", "w").write(s)
for p in (".mcp.json", ".agents/mcp.json", ".ai/mcp/mcp.json"):
    if os.path.exists(p):
        d = json.load(open(p))
        d["mcpServers"] = {k: v for k, v in d.get("mcpServers", {}).items() if not k.startswith("dendrite-synapse-")}
        open(p, "w").write(json.dumps(d, indent=2) + "\n")
PY
