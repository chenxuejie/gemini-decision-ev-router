# Vertex AI Decisions API — EV Cockpit Hybrid Voice Intent Router

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chenxuejie/gemini-decision-ev-router/blob/main/gemini_decision_ev_router.ipynb)

A lightweight, production-oriented **Colab / Jupyter Notebook** (plus standalone CLI) showing how to use **Vertex AI Gemini Decisions API (`gemini-decision-exp`)** as a **zero-output-token, calibrated System-1 router** in front of **Google Maps Places API (New)** and **`gemini-3.5-flash-lite` + Grounding with Google Maps**.

---

## Why Use Vertex AI Gemini Decisions API Here?

In automotive / in-vehicle voice assistants, routing every user utterance to a generative LLM with Grounding enabled is both **slow** and **expensive** (and loses structured `placeId` / real-time EV connector telemetry).

Using a single forward pass of **`gemini-decision-exp`** (`output_tokens = 0`), we simultaneously evaluate:
1. **`route_target` (`choice` + `include_none_of_above: true`)** — selects the optimal backend among 4 channels with calibrated probabilities + an `applicability` score for out-of-scope detection.
2. **`requires_realtime_geo` (`noul`)** — calibrated `P(true)` on whether live geospatial/POI lookup is needed.
3. **`requires_ev_telemetry` (`noul`)** — calibrated `P(true)` on whether structured EV charging metadata (kW power, connector types, live availability) is required.

```mermaid
flowchart LR
    U["In-Car Voice Utterance"] --> D["Vertex AI gemini-decision-exp<br/>(output_tokens = 0, ~350-500ms)"]
    D -->|"route_target = places_ev_charging<br/>(conf >= 0.80)"| P1["Places API (New)<br/>Enterprise EV Charge Options<br/>(kW, connectors, live stalls)"]
    D -->|"route_target = places_direct_nav<br/>(conf >= 0.80)"| P2["Places API (New) Pro<br/>(placeId, exact lat/lng)"]
    D -->|"route_target = gemini_maps_grounding<br/>(or low confidence fallback)"| G1["gemini-3.5-flash-lite<br/>+ Grounding with Google Maps"]
    D -->|"route_target = gemini_no_grounding<br/>(conf >= 0.80)"| G2["gemini-3.5-flash-lite<br/>(tools=[], $0 grounding)"]
```

---

## 4-Channel Routing Matrix & Benchmark Highlights

Verified end-to-end across 6 European EV cockpit voice queries (`sample_cases.json`) using `gemini-decision-exp` + `gemini-3.5-flash-lite` + Places API (New):

| Route Channel | Typical Utterance | Downstream Backend | Decision Confidence | Decision Latency | Output Tokens |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `places_ev_charging` | "Battery at 20%, find 150kW+ IONITY/EnBW fast chargers in Munich with free stalls" | Places API (New) Enterprise EV | 99.8% | ~430 ms | **0** |
| `places_direct_nav` | "Navigate to Munich Airport Terminal 2" / "Frankfurt Hbf South Parking coordinates" | Places API (New) Pro | 99.1% – 99.9% | ~375 – 540 ms | **0** |
| `gemini_maps_grounding` | "Recommend two family-friendly Italian restaurants in Munich (4.3+ rating, easy parking)" | `gemini-3.5-flash-lite` + Google Maps Grounding | 99.4% – 99.6% | ~345 – 455 ms | **0** |
| `gemini_no_grounding` | "How much should I tip at an Italian restaurant in Germany? Also set passenger AC to 22°C" | `gemini-3.5-flash-lite` (`tools=[]`) | 98.6% | ~365 ms | **0** |

### Calibrated Threshold Gating
Instead of blindly trusting a generative JSON string, `router.py` uses calibrated probabilities:
- **`applicability < APPLICABILITY_THRESHOLD` (default `0.70`)**: Out-of-scope utterance → safely escalates to `gemini_no_grounding`.
- **`confidence < CONFIDENCE_THRESHOLD` (default `0.80`)**: Ambiguous geo intent → escalates to `gemini_maps_grounding` (if `requires_realtime_geo >= 0.50`) or `gemini_no_grounding`.

---

## Quick Start

Requires **Python 3.10+** (standard library only — **zero third-party pip dependencies**).

```bash
# Required: Vertex AI project allowlisted for gemini-decision-exp
export GOOGLE_CLOUD_PROJECT="your-allowlisted-gcp-project-id"

# Optional: separate GCP project for Places API & gemini-3.5-flash-lite if different
# export DOWNSTREAM_CLOUD_PROJECT="your-downstream-gcp-project-id"

export DECISION_MODEL="gemini-decision-exp"
export DOWNSTREAM_MODEL="gemini-3.5-flash-lite"

# Authenticate with Application Default Credentials
gcloud auth application-default login

# 1. Route-only test (single utterance, no Places API required)
python3 router.py --route-only --query "Battery is at 18%, find a 150kW+ IONITY fast charger near Munich"

# 2. Run all 6 EV cockpit benchmark cases (route-only)
python3 router.py --route-only --benchmark

# 3. Full end-to-end execution (Decision Router + Places API + gemini-3.5-flash-lite)
python3 router.py --benchmark
```

---

## Project Structure

- **`gemini_decision_ev_router.ipynb`** — Primary interactive Colab / Jupyter notebook (self-contained, zero pip installs) covering auth, single-pass Decisions API routing, calibrated threshold gating, interactive testing, and the 6-case EV benchmark.
- `router.py` — Optional standalone CLI script with the same logic (`--query`, `--benchmark`, `--route-only`).
- `sample_cases.json` — 6 European EV cockpit voice test utterances across all 4 routing channels.
- `.env.example` — Configuration reference for GCP project(s), model IDs, and confidence/applicability thresholds.

## License

Apache License 2.0. See [LICENSE](LICENSE).
