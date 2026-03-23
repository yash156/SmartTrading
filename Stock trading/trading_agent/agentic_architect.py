"""
Agentic trading architect: LLM reasoning layer + tool-grounded context + execution gate.

This module turns the stack from “a model that prints a label” into an **agentic
pipeline**:

1. **Observe** — compile a structured snapshot (prices, regime, options, ML probs, votes).
2. **Analyze** — optional LLM call (**Anthropic** preferred if ``ANTHROPIC_API_KEY`` is set,
   else OpenAI-compatible) returns JSON: thesis, concerns, recommended_action, confidence.
3. **Decide** — **composite confidence** must reach ``ARCHITECT_MIN_CONFIDENCE`` (default
   **0.90**) before any trade is *executed*; otherwise the architect forces ``NO_TRADE``.

**Important:** Sustained **>90% directional accuracy** on real out-of-sample market
data is generally **not** a realistic target; this design uses a **90% confidence
threshold for acting**, which is how the system “only moves when it makes sense.”
Track realized precision on logged trades separately.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MIN_CONFIDENCE = 0.90


def _norm_sig(s: Any) -> str:
    """Normalize trade signal for comparisons (ensemble uses ``NO TRADE``, LLM JSON may use ``NO_TRADE``)."""
    t = str(s or "").strip().upper().replace(" ", "_")
    if t in ("CALL", "PUT", "NO_TRADE"):
        return t
    return "NO_TRADE"
# Default models (override with ANTHROPIC_MODEL / OPENAI_MODEL).
# Claude Sonnet 4: strong reasoning for trading architect; see Anthropic docs for aliases.
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
DEFAULT_OPENAI_MODEL = "gpt-5.4"


@dataclass
class ToolObservation:
    """Structured bundle produced by deterministic tools before any LLM call."""

    spot: float
    vix: float
    regime: str
    pcr: float
    iv_percentile: float
    oi_signal: str
    ml_signal: str
    ml_confidence: float
    ml_probs: dict[str, float]
    ensemble_signal: str
    ensemble_score: int
    votes: dict[str, str]
    sentiment: float
    timestamp_iso: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def tool_build_observation(
    *,
    df5_close: float,
    vix: float,
    regime_name: str,
    metrics: dict[str, Any],
    ml_pred: dict[str, Any],
    ensemble_result: dict[str, Any],
    sentiment: float,
    now: datetime | None = None,
) -> ToolObservation:
    """
    Assemble a single observation object from already-computed pipeline outputs.

    Args:
        df5_close: Last 5m close (spot proxy).
        vix: India VIX.
        regime_name: Regime label.
        metrics: Options metrics dict.
        ml_pred: ``ml_engine.predict_signal`` output.
        ensemble_result: ``EnsembleStrategy.evaluate`` output.
        sentiment: News sentiment compound.
        now: Optional timestamp.

    Returns:
        ``ToolObservation`` for LLM / gate.
    """
    ts = now.isoformat() if now else ""
    probs = ml_pred.get("probabilities") or {}
    if isinstance(probs, dict):
        probs_f = {str(k): float(v) for k, v in probs.items()}
    else:
        probs_f = {}
    return ToolObservation(
        spot=float(df5_close),
        vix=float(vix),
        regime=str(regime_name),
        pcr=float(metrics.get("pcr", 1.0)),
        iv_percentile=float(metrics.get("iv_percentile", 50.0)),
        oi_signal=str(metrics.get("oi_buildup_signal", "neutral")),
        ml_signal=str(ml_pred.get("signal", "NO TRADE")),
        ml_confidence=float(ml_pred.get("confidence", 0.0)),
        ml_probs=probs_f,
        ensemble_signal=str(ensemble_result.get("signal", "NO TRADE")),
        ensemble_score=int(ensemble_result.get("score", 0)),
        votes=dict(ensemble_result.get("votes") or {}),
        sentiment=float(sentiment),
        timestamp_iso=ts,
    )


def heuristic_vote_agreement(ensemble_result: dict[str, Any]) -> float:
    """
    Map 3-way vote agreement to [0,1] when LLM is unavailable.

    Args:
        ensemble_result: Must contain ``signal`` and ``votes``.

    Returns:
        1.0 if all three votes match the final consensus direction; lower otherwise.
    """
    sig = ensemble_result.get("signal", "NO TRADE")
    if sig == "NO TRADE":
        return 0.4
    votes = ensemble_result.get("votes") or {}
    vals = [votes.get("rules"), votes.get("ml"), votes.get("options")]
    match = sum(1 for v in vals if v == sig)
    return match / 3.0


def composite_confidence(
    obs: ToolObservation,
    llm_confidence: float,
    llm_aligns_with_ensemble: bool,
) -> float:
    """
    Blend ML directional probability, ensemble score, LLM confidence, and vote agreement.

    Args:
        obs: Current observation.
        llm_confidence: Architect model self-reported confidence [0,1].
        llm_aligns_with_ensemble: Whether LLM action matches ensemble signal.

    Returns:
        Scalar in [0,1]. Intended to be compared to ``ARCHITECT_MIN_CONFIDENCE``.
    """
    sig = obs.ensemble_signal
    probs = obs.ml_probs
    if sig == "CALL":
        p_dir = probs.get("CALL", obs.ml_confidence)
    elif sig == "PUT":
        p_dir = probs.get("PUT", obs.ml_confidence)
    else:
        p_dir = probs.get("NEUTRAL", 1.0 - obs.ml_confidence)

    score_norm = max(0.0, min(1.0, obs.ensemble_score / 20.0))
    agree = heuristic_vote_agreement(
        {"signal": sig, "votes": obs.votes},
    )
    llm_part = llm_confidence * (1.0 if llm_aligns_with_ensemble else 0.55)

    comp = (
        0.38 * float(p_dir)
        + 0.28 * score_norm
        + 0.24 * llm_part
        + 0.10 * agree
    )
    return float(max(0.0, min(1.0, comp)))


def _parse_json_loose(text: str) -> dict[str, Any]:
    """Extract JSON object from model output (handles minor markdown wrapping)."""
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("No JSON object in LLM output")
    return json.loads(m.group(0))


def _architect_system_prompt() -> str:
    """Shared system instructions for OpenAI and Anthropic."""
    return (
        "You are a risk-averse NIFTY options trading architect. "
        "You receive ONLY structured JSON facts (no live web access). "
        "Reply with a single JSON object with keys: "
        "recommended_action (CALL|PUT|NO_TRADE), confidence (0-1 float), "
        "thesis (string), concerns (array of strings), "
        "phase (one of: observe|analyze|decide). "
        "Be conservative: if facts conflict or VIX/IV is extreme, prefer NO_TRADE."
    )


def _architect_user_json(obs: ToolObservation) -> str:
    """Serialize observation for the LLM user message."""
    payload = {
        "observation": {
            "spot": obs.spot,
            "vix": obs.vix,
            "regime": obs.regime,
            "pcr": obs.pcr,
            "iv_percentile": obs.iv_percentile,
            "oi_signal": obs.oi_signal,
            "ml": {
                "signal": obs.ml_signal,
                "confidence": obs.ml_confidence,
                "probabilities": obs.ml_probs,
            },
            "ensemble": {
                "signal": obs.ensemble_signal,
                "score": obs.ensemble_score,
                "votes": obs.votes,
            },
            "sentiment": obs.sentiment,
            "time": obs.timestamp_iso,
        }
    }
    return json.dumps(payload, indent=2)


def _normalize_llm_json(out: dict[str, Any]) -> dict[str, Any]:
    """Normalize parsed JSON into architect dict."""
    action = str(out.get("recommended_action", "NO_TRADE")).upper()
    if action not in ("CALL", "PUT", "NO_TRADE"):
        action = "NO_TRADE"
    conf = float(out.get("confidence", 0.0))
    conf = max(0.0, min(1.0, conf))
    return {
        "recommended_action": action,
        "confidence": conf,
        "thesis": str(out.get("thesis", "")),
        "concerns": list(out.get("concerns") or []),
        "phase": str(out.get("phase", "decide")),
    }


def _call_anthropic_architect(
    obs: ToolObservation,
    model: str,
    api_key: str,
) -> dict[str, Any]:
    """
    Call Anthropic Messages API (Claude Sonnet / Opus recommended).

    Args:
        obs: Observation bundle.
        model: Anthropic model id (e.g. ``claude-sonnet-4-20250514``).
        api_key: Anthropic API key.

    Returns:
        Normalized architect dict.
    """
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("Install anthropic package: pip install anthropic") from e

    system = _architect_system_prompt()
    user = _architect_user_json(obs)
    user_prompt = (
        user
        + "\n\nRespond with only a JSON object (no markdown fences, no other text)."
    )

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=2048,
        temperature=0.15,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
    )
    raw = ""
    for block in msg.content:
        if hasattr(block, "text"):
            raw += block.text
    if not raw:
        raise RuntimeError("Empty Anthropic response")
    out = _parse_json_loose(raw)
    return _normalize_llm_json(out)


def _call_openai_architect(
    obs: ToolObservation,
    model: str,
    api_key: str,
    base_url: str | None,
) -> dict[str, Any]:
    """Call OpenAI Chat Completions with JSON mode."""
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("Install openai package: pip install openai") from e

    system = _architect_system_prompt()
    user = _architect_user_json(obs)
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.15,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    raw = resp.choices[0].message.content or "{}"
    out = _parse_json_loose(raw)
    return _normalize_llm_json(out)


def call_llm_architect(
    obs: ToolObservation,
    *,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """
    Query an LLM for a structured architect decision.

    Provider selection (``LLM_PROVIDER``):

    - ``anthropic`` — Anthropic only (requires ``ANTHROPIC_API_KEY``).
    - ``openai`` — OpenAI-only (requires ``OPENAI_API_KEY`` or ``LLM_API_KEY``).
    - ``auto`` or unset — use **Anthropic** if ``ANTHROPIC_API_KEY`` is set, else OpenAI.

    Default Anthropic model: ``claude-sonnet-4-20250514`` (strong reasoning; override
    ``ANTHROPIC_MODEL`` if your account uses a different id).

    Args:
        obs: Observation bundle.
        model: Optional model override (provider-specific).
        base_url: Optional OpenAI-compatible base URL (OpenAI path only).

    Returns:
        Dict with at least ``recommended_action``, ``confidence``, ``thesis``, ``concerns``.

    Raises:
        RuntimeError: If the API call fails (caller may fall back).
    """
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
    base = base_url or os.environ.get("OPENAI_BASE_URL")

    if provider == "openai":
        if not openai_key:
            raise RuntimeError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set")
        m = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        return _call_openai_architect(obs, m, openai_key, base)

    if provider == "anthropic":
        if not anthropic_key:
            raise RuntimeError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set")
        m = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        return _call_anthropic_architect(obs, m, anthropic_key)

    # auto: prefer Anthropic when key present
    if anthropic_key:
        m = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        return _call_anthropic_architect(obs, m, anthropic_key)

    if openai_key:
        m = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        return _call_openai_architect(obs, m, openai_key, base)

    raise RuntimeError(
        "No LLM API key: set ANTHROPIC_API_KEY and/or OPENAI_API_KEY (or LLM_API_KEY)"
    )


def llm_fallback_decision(obs: ToolObservation) -> dict[str, Any]:
    """
    Deterministic architect when no LLM is configured (still agentic structure).

    Args:
        obs: Observation.

    Returns:
        Pseudo-LLM dict using vote agreement and score as confidence proxy.
    """
    agree = heuristic_vote_agreement({"signal": obs.ensemble_signal, "votes": obs.votes})
    score_boost = max(0.0, min(1.0, obs.ensemble_score / 20.0))
    conf = 0.5 * agree + 0.5 * score_boost
    return {
        "recommended_action": obs.ensemble_signal,
        "confidence": float(max(0.0, min(1.0, conf))),
        "thesis": "Heuristic architect: agreement between rules, ML, and options votes.",
        "concerns": [] if obs.ensemble_signal != "NO TRADE" else ["Ensemble abstained"],
        "phase": "decide",
    }


def run_agentic_decision(
    ensemble_result: dict[str, Any],
    ml_pred: dict[str, Any],
    metrics: dict[str, Any],
    regime_name: str,
    vix: float,
    sentiment: float,
    spot: float,
    now: datetime | None = None,
    min_confidence: float | None = None,
) -> dict[str, Any]:
    """
    Apply the full agentic gate: observation → (LLM or fallback) → composite → execute?

    Args:
        ensemble_result: Output of ``EnsembleStrategy.evaluate``.
        ml_pred: ML classifier output.
        metrics: Options metrics.
        regime_name: Regime label.
        vix: VIX level.
        sentiment: News sentiment.
        spot: Underlying price.
        now: Current time.
        min_confidence: Override for gate (else env ``ARCHITECT_MIN_CONFIDENCE`` or 0.9).

    Returns:
        Dict including ``signal`` (possibly forced NO_TRADE), ``gate_passed``,
        ``composite_confidence``, ``architect``, ``phases``.
    """
    min_c = min_confidence
    if min_c is None:
        min_c = float(os.environ.get("ARCHITECT_MIN_CONFIDENCE", str(DEFAULT_MIN_CONFIDENCE)))
    phases: list[str] = ["observe", "analyze", "decide"]

    obs = tool_build_observation(
        df5_close=spot,
        vix=vix,
        regime_name=regime_name,
        metrics=metrics,
        ml_pred=ml_pred,
        ensemble_result=ensemble_result,
        sentiment=sentiment,
        now=now,
    )

    ens_sig = ensemble_result.get("signal", "NO TRADE")
    if _norm_sig(ens_sig) == "NO_TRADE":
        return {
            "signal": "NO TRADE",
            "gate_passed": False,
            "composite_confidence": 0.0,
            "ensemble_signal": "NO TRADE",
            "architect_reason": "Ensemble abstained — architect does not trade.",
            "architect": None,
            "llm": None,
            "phases": phases,
        }

    use_llm = os.environ.get("USE_LLM_ARCHITECT", "true").lower() in ("1", "true", "yes")
    llm_out: dict[str, Any]
    if use_llm:
        try:
            llm_out = call_llm_architect(obs)
        except Exception as e:
            logger.warning("LLM architect unavailable (%s); using heuristic fallback", e)
            llm_out = llm_fallback_decision(obs)
    else:
        llm_out = llm_fallback_decision(obs)

    llm_action = llm_out.get("recommended_action", "NO TRADE")
    llm_conf = float(llm_out.get("confidence", 0.0))
    aligns = _norm_sig(llm_action) == _norm_sig(ens_sig) or _norm_sig(llm_action) == "NO_TRADE"

    # Strong LLM veto: explicitly NO_TRADE with high confidence
    if (
        _norm_sig(llm_action) == "NO_TRADE"
        and llm_conf >= 0.85
        and os.environ.get("ARCHITECT_ALLOW_LLM_VETO", "true").lower() in ("1", "true", "yes")
    ):
        return {
            "signal": "NO TRADE",
            "gate_passed": False,
            "composite_confidence": composite_confidence(obs, llm_conf, aligns),
            "ensemble_signal": ens_sig,
            "architect_reason": f"LLM veto (conf={llm_conf:.2f}): {llm_out.get('thesis', '')}",
            "architect": {"llm": llm_out, "observation": asdict(obs)},
            "llm": llm_out,
            "phases": phases,
        }

    comp = composite_confidence(obs, llm_conf, aligns)
    passed = comp >= min_c

    reason = (
        f"Composite {comp:.3f} vs min {min_c:.3f} — "
        f"{'EXECUTE' if passed else 'BLOCKED'}"
    )
    if not passed:
        return {
            "signal": "NO TRADE",
            "gate_passed": False,
            "composite_confidence": comp,
            "ensemble_signal": ens_sig,
            "architect_reason": reason + f" | LLM thesis: {llm_out.get('thesis', '')[:200]}",
            "architect": {"llm": llm_out, "observation": asdict(obs)},
            "llm": llm_out,
            "phases": phases,
        }

    return {
        "signal": ens_sig,
        "gate_passed": True,
        "composite_confidence": comp,
        "ensemble_signal": ens_sig,
        "architect_reason": reason,
        "architect": {"llm": llm_out, "observation": asdict(obs)},
        "llm": llm_out,
        "phases": phases,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo_ens = {
        "signal": "CALL",
        "score": 18,
        "votes": {"rules": "CALL", "ml": "CALL", "options": "CALL"},
        "reason": "test",
        "regime": "TRENDING_UP",
    }
    demo_ml = {
        "signal": "CALL",
        "confidence": 0.95,
        "probabilities": {"CALL": 0.95, "PUT": 0.03, "NEUTRAL": 0.02},
    }
    demo_m = {"pcr": 1.3, "iv_percentile": 30, "oi_buildup_signal": "bullish"}
    out = run_agentic_decision(
        demo_ens,
        demo_ml,
        demo_m,
        "TRENDING_UP",
        16.0,
        0.1,
        24000.0,
        min_confidence=0.90,
    )
    print(json.dumps(out, indent=2, default=str))
