#!/usr/bin/env python3
"""EV Cockpit Hybrid Voice Intent Router using Vertex AI Gemini Decisions API.

Routes in-vehicle voice utterances in a single zero-output-token forward pass
(`gemini-decision-exp` on Vertex AI) to the optimal downstream channel:
  1. places_ev_charging    -> Google Maps Places API (New) Enterprise EV
  2. places_direct_nav     -> Google Maps Places API (New) Pro
  3. gemini_maps_grounding -> gemini-3.5-flash-lite + Grounding with Google Maps
  4. gemini_no_grounding   -> gemini-3.5-flash-lite (tools=[], zero grounding cost)

Standard library only (Python 3.10+); no third-party dependencies required.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# --- Configuration (via environment variables) -------------------------------
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
DOWNSTREAM_CLOUD_PROJECT = os.getenv("DOWNSTREAM_CLOUD_PROJECT", "").strip() or GOOGLE_CLOUD_PROJECT

DECISION_MODEL = os.getenv("DECISION_MODEL", "gemini-decision-exp")
DOWNSTREAM_MODEL = os.getenv("DOWNSTREAM_MODEL", "gemini-3.5-flash-lite")

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))
APPLICABILITY_THRESHOLD = float(os.getenv("APPLICABILITY_THRESHOLD", "0.70"))

_CACHED_TOKEN: str | None = None


def get_gcp_access_token() -> str:
    """Fetch an OAuth2 access token from ADC or active gcloud account (non-interactive)."""
    global _CACHED_TOKEN
    if _CACHED_TOKEN:
        return _CACHED_TOKEN
    env_token = os.getenv("GOOGLE_CLOUD_ACCESS_TOKEN", "").strip()
    if env_token:
        _CACHED_TOKEN = env_token
        return _CACHED_TOKEN
    for cmd in (
        ["gcloud", "auth", "application-default", "print-access-token"],
        ["gcloud", "auth", "print-access-token"],
    ):
        try:
            tok = subprocess.check_output(
                cmd,
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).decode().strip()
            if tok:
                _CACHED_TOKEN = tok
                return _CACHED_TOKEN
        except Exception:
            continue
    raise RuntimeError(
        "Unable to obtain GCP access token. Run `gcloud auth application-default login` "
        "or set GOOGLE_CLOUD_ACCESS_TOKEN."
    )


def post_json(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: int = 45,
) -> tuple[int, float, dict[str, Any]]:
    """POST JSON payload and return (http_status, latency_ms, parsed_json)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (time.perf_counter() - t0) * 1000.0, json.loads(raw)
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")[:800]
        return err.code, (time.perf_counter() - t0) * 1000.0, {"error": err_body}


def build_decision_payload(utterance: str, model: str) -> dict[str, Any]:
    """Construct the single-pass multi-question Decisions API request."""
    return {
        "model": model,
        "input": f"In-vehicle EV overseas voice assistant utterance: {utterance}",
        "questions": {
            "route_target": {
                "type": "choice",
                "instructions": "Select the optimal backend route for this in-car voice request.",
                "criteria": {
                    "places_ev_charging": (
                        "User asks to find EV charging stations, fast chargers (kW), "
                        "connector types, or real-time charger stall availability."
                    ),
                    "places_direct_nav": (
                        "User asks for direct navigation to a specific named place, airport, "
                        "train station, exact address, or parking entrance."
                    ),
                    "gemini_maps_grounding": (
                        "User asks for open-ended semantic POI discovery, dining/cafe "
                        "recommendations with subjective constraints (kid-friendly, quiet, "
                        "scenic, good reviews), or review summaries."
                    ),
                    "gemini_no_grounding": (
                        "General knowledge, tipping etiquette, vehicle control (AC/music), "
                        "or conversational follow-up that does NOT need live POI/geo search."
                    ),
                },
                "include_none_of_above": True,
            },
            "requires_realtime_geo": {
                "type": "noul",
                "instructions": "Does fulfilling this request require live geospatial / POI lookup?",
                "criteria": {
                    "true_description": "Needs real-time local POI, address, coordinates, or charging station lookup",
                    "false_description": "Can be answered purely from general knowledge, prior context, or car controls",
                },
            },
            "requires_ev_telemetry": {
                "type": "noul",
                "instructions": (
                    "Does this request require structured EV charging metadata "
                    "(kW power, connector type, stall availability)?"
                ),
                "criteria": {
                    "true_description": "Explicitly asks for EV charger power, connectors, or charging station status",
                    "false_description": "Not an EV charging lookup",
                },
            },
        },
    }


def call_decision_api(utterance: str) -> tuple[int, float, dict[str, Any]]:
    """Invoke Vertex AI Decisions API (`gemini-decision-exp`, global)."""
    if not GOOGLE_CLOUD_PROJECT:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT is required to call Vertex AI Decisions API.")
    payload = build_decision_payload(utterance, DECISION_MODEL)
    url = (
        f"https://aiplatform.googleapis.com/v1beta1/projects/{GOOGLE_CLOUD_PROJECT}"
        f"/locations/global/decisions"
    )
    headers = {"Authorization": f"Bearer {get_gcp_access_token()}"}
    return post_json(url, payload, headers)


def apply_threshold_gate(decision_response: dict[str, Any]) -> dict[str, Any]:
    """Apply calibrated confidence & applicability gating to produce the final route."""
    answers = decision_response.get("answers", {})
    rt = answers.get("route_target", {})
    raw_choice = rt.get("choice") or "gemini_no_grounding"
    confidence = float(rt.get("confidence", 0.0))
    applicability = float(rt.get("applicability", 1.0))
    geo_prob = float(answers.get("requires_realtime_geo", {}).get("true_probability", 0.0))
    ev_prob = float(answers.get("requires_ev_telemetry", {}).get("true_probability", 0.0))

    gate_reason = "direct_high_confidence"
    final_route = raw_choice

    if applicability < APPLICABILITY_THRESHOLD:
        final_route = "gemini_no_grounding"
        gate_reason = f"out_of_scope_fallback (applicability={applicability:.3f} < {APPLICABILITY_THRESHOLD})"
    elif confidence < CONFIDENCE_THRESHOLD:
        final_route = "gemini_maps_grounding" if geo_prob >= 0.50 else "gemini_no_grounding"
        gate_reason = f"low_confidence_escalation (conf={confidence:.3f} < {CONFIDENCE_THRESHOLD}, geo_p={geo_prob:.3f})"

    usage = decision_response.get("usage", {})
    return {
        "raw_choice": raw_choice,
        "final_route": final_route,
        "gate_reason": gate_reason,
        "confidence": round(confidence, 4),
        "applicability": round(applicability, 4),
        "probabilities": {k: round(float(v), 4) for k, v in rt.get("probabilities", {}).items()},
        "requires_realtime_geo_prob": round(geo_prob, 4),
        "requires_ev_telemetry_prob": round(ev_prob, 4),
        "input_tokens": usage.get("total_input_tokens", 0),
        "output_tokens": usage.get("total_output_tokens", 0),
    }


def execute_downstream(route: str, utterance: str, places_query: str, lat: float, lng: float) -> dict[str, Any]:
    """Execute the selected downstream channel on Google Cloud / Maps Platform."""
    exec_project = DOWNSTREAM_CLOUD_PROJECT or GOOGLE_CLOUD_PROJECT
    if not exec_project:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT (or DOWNSTREAM_CLOUD_PROJECT) is required for downstream execution "
            "(or pass --route-only)."
        )
    token = get_gcp_access_token()
    base_headers = {"Authorization": f"Bearer {token}", "X-Goog-User-Project": exec_project}

    if route in ("places_ev_charging", "places_direct_nav"):
        field_mask = (
            "places.id,places.displayName,places.formattedAddress,places.location,places.evChargeOptions"
            if route == "places_ev_charging"
            else "places.id,places.displayName,places.formattedAddress,places.location"
        )
        code, dt_ms, resp = post_json(
            "https://places.googleapis.com/v1/places:searchText",
            {
                "textQuery": places_query or utterance,
                "maxResultCount": 3,
                "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lng}, "radius": 8000.0}},
            },
            {**base_headers, "X-Goog-FieldMask": field_mask},
        )
        places = resp.get("places", []) if code == 200 else []
        top = places[0] if places else {}
        return {
            "backend": "Places API (New) Enterprise/EV" if route == "places_ev_charging" else "Places API (New) Pro",
            "status": code,
            "latency_ms": round(dt_ms, 1),
            "top_place": top.get("displayName", {}).get("text"),
            "place_id": top.get("id"),
            "ev_connector_groups": len(top.get("evChargeOptions", {}).get("connectorAggregation", [])),
        }

    url = (
        f"https://aiplatform.googleapis.com/v1/projects/{exec_project}"
        f"/locations/global/publishers/google/models/{DOWNSTREAM_MODEL}:generateContent"
    )
    if route == "gemini_maps_grounding":
        body = {
            "systemInstruction": {
                "parts": [{"text": "You are an EV in-vehicle voice assistant. Give a concise TTS-friendly recommendation (under 100 words) using at most 1 Maps lookup."}]
            },
            "contents": [{"role": "user", "parts": [{"text": utterance}]}],
            "tools": [{"googleMaps": {}}],
            "toolConfig": {"retrievalConfig": {"latLng": {"latitude": lat, "longitude": lng}}},
            "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
        }
        backend_name = f"{DOWNSTREAM_MODEL} + Grounding with Google Maps"
    else:
        body = {
            "systemInstruction": {
                "parts": [{"text": "You are an EV in-vehicle voice assistant. Answer concisely for TTS playback without web or map search."}]
            },
            "contents": [{"role": "user", "parts": [{"text": utterance}]}],
            "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
        }
        backend_name = f"{DOWNSTREAM_MODEL} (No Grounding)"

    code, dt_ms, resp = post_json(url, body, base_headers)
    cand = resp.get("candidates", [{}])[0] if code == 200 else {}
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    return {
        "backend": backend_name,
        "status": code,
        "latency_ms": round(dt_ms, 1),
        "reply_preview": text[:160].replace("\n", " "),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Vertex AI Gemini Decisions API EV Cockpit Hybrid Router")
    parser.add_argument("--query", type=str, help="Route a single custom utterance")
    parser.add_argument("--lat", type=float, default=48.1351, help="Vehicle latitude (default: Munich)")
    parser.add_argument("--lng", type=float, default=11.5820, help="Vehicle longitude (default: Munich)")
    parser.add_argument("--benchmark", action="store_true", help="Run all cases in sample_cases.json")
    parser.add_argument("--cases", type=str, default=str(Path(__file__).with_name("sample_cases.json")))
    parser.add_argument("--route-only", action="store_true", help="Only run Decisions API routing (skip downstream)")
    parser.add_argument("--json-out", type=str, help="Optional path to save JSON results")
    args = parser.parse_args()

    if not args.query and not args.benchmark:
        parser.print_help()
        return 1

    cases: list[dict[str, Any]]
    if args.query:
        cases = [{
            "id": "custom_query",
            "utterance": args.query,
            "places_query": args.query,
            "lat_lng": [args.lat, args.lng],
            "expected": None,
        }]
    else:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))

    results = []
    hits = 0
    total_expected = 0

    for c in cases:
        code, dec_ms, raw_resp = call_decision_api(c["utterance"])
        if code != 200:
            print(f"[{c['id']}] ERROR {code}: {raw_resp}", file=sys.stderr)
            continue

        decision = apply_threshold_gate(raw_resp)
        decision["latency_ms"] = round(dec_ms, 1)

        expected = c.get("expected")
        hit_str = ""
        if expected:
            total_expected += 1
            is_hit = decision["final_route"] == expected
            hits += int(is_hit)
            hit_str = f" hit={is_hit}"

        gate_note = ""
        if decision["gate_reason"] != "direct_high_confidence":
            gate_note = f" [{decision['gate_reason']}]"

        downstream = None
        if not args.route_only:
            lat, lng = c["lat_lng"]
            downstream = execute_downstream(
                decision["final_route"], c["utterance"], c.get("places_query", ""), lat, lng
            )

        print(
            f"[{c['id']:22s}] dec={dec_ms:5.1f}ms (in={decision['input_tokens']}, out={decision['output_tokens']}) "
            f"-> {decision['final_route']:22s} (conf={decision['confidence']:.4f}, app={decision['applicability']:.4f}{hit_str}){gate_note}"
        )
        if downstream:
            print(f"    downstream: {downstream['backend']} | status={downstream['status']} | {downstream['latency_ms']}ms")

        results.append({"id": c["id"], "utterance": c["utterance"], "decision": decision, "downstream": downstream})

    if total_expected:
        print(f"\nRouting Accuracy: {hits}/{total_expected} ({hits / total_expected * 100:.1f}%)")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved results to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
