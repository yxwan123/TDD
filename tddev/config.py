"""Central configuration: models, providers, keys, budgets, paths."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FIXTURES_DIR = REPO_ROOT / "fixtures"
RUNS_DIR = REPO_ROOT / "runs"

# Experiment constants (paper-aligned; see paper §4)
MAX_ATTEMPTS = 5            # K, uniform for Whole-Project AND Incremental
# Iteration caps are SAFETY RAILS against runaway loops, not budgets: they must not
# bind in practice (cap-hits are flagged; analysis reports usage so this is checkable).
DEV_MAX_ITERS = 30          # per implement()/fix() call — identical in A, B, and D
AGENTIC_MAX_ITERS = 100     # single self-directed Agentic-TDD session (incl. tool calls)
AGENTIC_MAX_BATCHES = 25    # run_tests calls in one self-directed session. Runaway
                            # protection only — one batch is N tests x ~24 tester turns,
                            # so an unbounded session can spend enormous amounts. Normal
                            # C uses well under 10; a broken-tool pilot C made 199.


def oc_steps(cond: str, n_tcs: int) -> int:
    """Total agent turns for ONE OpenCode session.

    The APIDev arm spends K attempts x DEV_MAX_ITERS per call, so its Incremental total
    scales with suite size — every feature gets its own K attempts. Collapsing that into
    a single session does not change how much work the strategy has to do, so the ceiling
    is the same total. Measured on the four APIDev n=20 runs: B used 37-111 turns per
    test case (max 1112) and never reached this ceiling, while A is cap-bound at 150.
    A single flat cap would starve B at roughly one feature in six.
    """
    if cond == "B":
        return MAX_ATTEMPTS * DEV_MAX_ITERS * max(1, n_tcs)
    if cond == "A":
        return MAX_ATTEMPTS * DEV_MAX_ITERS
    return AGENTIC_MAX_ITERS


def tester_iters(n_steps: int) -> int:
    """Adaptive testing-agent iteration budget; verdict forced on the last turn.
    One or two steps usually means a compound high-level task (e.g. a raw
    benchmark instruction that implies register/login/navigate) — give it room."""
    if n_steps <= 2:
        return 20
    return min(24, max(12, 2 * n_steps + 2))


# Fixed judge for all harness-side (scored) evaluations, every combination.
# Only agent-facing test tools (condition C) follow the combination's backbone.
JUDGE = {"provider": "anthropic", "model": "claude-sonnet-4-6"}
INFRA_RETRIES = 1           # re-runs of a test evaluation after an `error` outcome
ACTION_TIMEOUT_MS = 5000    # per Playwright action
SEED = 42

MODELS = {
    "sonnet": {"provider": "anthropic", "model": "claude-sonnet-4-6", "vision": True},
    # Qwen-3.5-397B via OpenRouter (vision verified). Thinking disabled:
    # `reasoning {enabled: false}` verified to cut idle output tokens 238 -> 1.
    "qwen397or": {"provider": "openrouter", "model": "qwen/qwen3.5-397b-a17b",
                  "vision": True, "thinking": False},
    # MiniMax M3 on Together serverless. Verified: tool-calling, vision, and
    # `reasoning {enabled: false}` all work (idle output 23 -> 2 tokens).
    "minimax_m3": {"provider": "together", "model": "MiniMaxAI/MiniMax-M3",
                   "vision": True, "thinking": False},
    # Same weights via OpenRouter. Reasoning is ON by default there, so
    # `thinking: False` matters (and routing must be pinned, see below).
    "minimax_m3or": {"provider": "openrouter", "model": "minimax/minimax-m3",
                     "vision": True, "thinking": False},
}

TOGETHER_BASE_URL = "https://api.together.ai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# OpenRouter fans one model out across many upstreams, and they DIFFER in whether they
# honor `reasoning: {enabled: false}`. Audited for MiniMax M3 with a prompt that
# reliably elicits reasoning (2026-08-02): novita and parasail REASON ANYWAY (178-192
# reasoning tokens, 428-475 completion); deepinfra, gmicloud, minimax, morph, venice and
# together comply (0 reasoning, 68-110 completion). Unpinned, a no-thinking run reasons
# at random depending on routing.
#
# Pin to measured-compliant upstreams ONLY, with fallbacks off so an outage fails loudly
# instead of silently rerouting to a reasoning one. Both listed here are fp8, so the
# fallback does not change quantization; the pin also fixes the serving stack for
# provenance. Compliance is per (upstream, model) — Parasail complies for Qwen397 and
# not for MiniMax — so re-audit before pinning a new model.
#
# The pin is applied ONLY to calls that do not force a tool choice. Forced tool calling
# with images is served by Parasail alone, which is not reasoning-compliant, so pinning
# such a call leaves OpenRouter no endpoint and it 404s — that is exactly what killed
# every tester call in a 5-case pilot. Dev agents (the overwhelming majority of tokens)
# do not force tool choice, so they still get the pin; the tester routes freely.
OPENROUTER_PIN = {"minimax/minimax-m3": ["deepinfra/fp8", "minimax/fp8"]}


# Forced tool choice WITH images is served by only a few upstreams (the rest 404), and
# the routing among them is not stable: on 2026-08-04 an upstream entered rotation that
# answers `400 invalid request params` to that request shape, which cost one B cell 41 of
# 66 loop evaluations. These three were verified to serve it; reasoning compliance is NOT
# a criterion here (forced calls cannot use the reasoning-compliant pin anyway, and
# disabling reasoning is a cost measure).
OPENROUTER_TOOL_PIN = {"minimax/minimax-m3": ["venice/fp8", "parasail/fp8", "morph"]}


def openrouter_routing(model: str, force_tool: bool = False) -> dict | None:
    """Request-body routing: keep a call on upstreams that can actually serve it.

    Unforced calls pin for reasoning compliance (cost); forced-tool calls pin for
    capability, since most upstreams reject that shape outright.
    """
    tags = (OPENROUTER_TOOL_PIN if force_tool else OPENROUTER_PIN).get(model)
    return {"order": tags, "allow_fallbacks": False} if tags else None


VISION_MODELS = {m["model"] for m in MODELS.values() if m.get("vision")}
NO_THINKING_MODELS = {m["model"] for m in MODELS.values() if m.get("thinking") is False}

# combo name -> (dev agent kind, model key[, loop-feedback model key])
COMBOS = {
    "apidev_sonnet": ("apidev", "sonnet"),
    "apidev_qwen397or": ("apidev", "qwen397or"),
    "apidev_minimax_m3": ("apidev", "minimax_m3"),           # Together serverless
    "apidev_minimax_m3or": ("apidev", "minimax_m3or"),       # OpenRouter
    # hybrid diagnostic: Qwen builds, Sonnet gives loop feedback. Isolates whether
    # the loop's value is limited by feedback quality rather than repair ability.
    "apidev_qwen397or_fbsonnet": ("apidev", "qwen397or", "sonnet"),
    "opencode_minimax_m3or": ("opencode", "minimax_m3or"),   # OpenRouter (paper)
    "opencode_minimax_m3": ("opencode", "minimax_m3"),       # Together serverless
    "opencode_sonnet": ("opencode", "sonnet"),               # needs an Anthropic API key
}

CONDITIONS = ("A", "B", "C", "D")  # A=Whole-Project B=Incremental C=Agentic D=Non-TDD


def _key_from_file(label: str) -> str | None:
    f = REPO_ROOT / "key.txt"
    if not f.exists():
        return None
    for line in f.read_text().splitlines():
        if line.strip().lower().startswith(label.lower() + ":"):
            return line.split(":", 1)[1].strip()
    return None


def api_key(provider: str) -> str:
    """Env var wins; falls back to key.txt (gitignored) at repo root."""
    env = {"anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY",
           "together": "TOGETHER_API_KEY"}[provider]
    key = os.environ.get(env) or _key_from_file(provider)
    if not key:
        raise RuntimeError(f"No API key for {provider}: set ${env} or add '{provider}: <key>' to key.txt")
    return key


def anthropic_auth() -> dict:
    """Anthropic credentials: a Claude subscription OAuth token (`claude setup-token`)
    or an API key. OAuth tokens are recognized by their sk-ant-oat prefix regardless
    of which label/env var they arrive under."""
    cred = (os.environ.get("ANTHROPIC_AUTH_TOKEN") or _key_from_file("anthropic-token")
            or os.environ.get("ANTHROPIC_API_KEY") or _key_from_file("anthropic"))
    if not cred:
        raise RuntimeError("No Anthropic credentials: run `claude setup-token` and add "
                           "'anthropic-token: <token>' to key.txt")
    if cred.startswith("sk-ant-oat"):
        return {"auth_token": cred}
    return {"api_key": cred}


@dataclass
class Combo:
    """One experimental combination, resolved and ready to use."""
    name: str
    agent_kind: str
    provider: str
    model: str
    fb_provider: str          # loop-feedback tester (A/B feedback + C's run_tests)
    fb_model: str             # defaults to the backbone; differs only for hybrids
    conditions: tuple[str, ...] = CONDITIONS

    @property
    def is_hybrid(self) -> bool:
        return self.fb_model != self.model

    @classmethod
    def resolve(cls, name: str) -> Combo:
        agent_kind, model_key, *fb = COMBOS[name]
        m, f = MODELS[model_key], MODELS[fb[0] if fb else model_key]
        return cls(name=name, agent_kind=agent_kind, provider=m["provider"], model=m["model"],
                   fb_provider=f["provider"], fb_model=f["model"])
