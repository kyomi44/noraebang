---
description: Norae North Star & Operating Model — always-on product, research, and engineering doctrine.
---

# Norae North Star & Operating Model

## 1. Core Problem Separation

To scale quality and eliminate manual bottlenecks, we separate karaoke generation into two distinct domains:

### A. Objective Correctness (Engineering Hill-Climbing)

* **Definition:** Ground-truth fidelity to the original recording.
  * Every sung word is accurately transcribed.
  * Every word and syllable starts, progresses, and ends naturally in exact sync with the performance.
  * Both Official and Transcribed lyrics synchronize cleanly to the audio.
  * Vocal stem/role assignment (lead vs. backing) never compromises timing accuracy.
* **Standard:** Any failure in this domain is an **engineering defect**. Human verification is a temporary diagnostic signal, not a permanent workflow step.

### B. Subjective Arrangement (Product & Musical Decision)

* **Definition:** Determining the optimal karaoke experience *after* all vocals are accurately identified, transcribed, and timed.
  * Deciding which vocal lines the singer performs versus which harmonies/backing vocals remain audible (e.g., deciding whether the lower harmony in *Milk* stays audible).
* **Standard:** Evaluated by musical feel and user experience, built atop an already accurate transcription and timing foundation.

---

## 2. North Star Metrics (In Priority Order)

Our primary focus is shifting from aggregate word-level accuracy (where 98% can still yield a frustrating experience) to **first-attempt perfection at the song level**.

| Priority | Metric | Ultimate Target |
| :--- | :--- | :--- |
| **1** | **Songs requiring zero timing corrections (first attempt)** | **100%** |
| **2** | **Missing or incorrectly transcribed lyrics** | **0** |
| **3** | **Catastrophic timing errors** | **0** |
| **4** | **Human verification time per song** | **0 minutes** |

### Systemic Learning Loop

* Individual feedback (early, late, missing, or misheard words) must not be treated as one-off patches.
* Every reported defect serves as evidence to eliminate an **entire class of failures**.
* Progress is measured by whether **subsequent, unseen songs** improve without manual intervention.

---

## 3. Ownership & Operating Cadence

* **Technical Direction (Engineering):** Engineering owns the autonomous hill-climb toward Objective Correctness—driving architecture, metrics, and systemic fixes without needing micromanagement or speculative technical steering.
* **Product & Quality Oversight (Human Ear):**
  * **Transition Goal:** Shift away from verifying individual timestamps and toward occasionally evaluating whether Norae's **subjective musical arrangement decisions** feel right.
  * **Exception-Based Intervention:** Step into the objective correctness loop *only* as a circuit breaker when a macro regression or negative trend becomes evident across phases of updates.

---

## 4. Permanent Research & Engineering Guardrails

* **Blind Prospective Integrity:** Always freeze one-shot predictions across competing arms (`scripts/freeze_unseen_artist_track.py`) *before* listening to, inspecting, or optimizing against a new unseen track. Never write song-specific rules.
* **Strict Domain Decoupling:** Acoustic timing and transcription must remain mathematically invariant to editorial punctuation, parentheses, purple/white vocal-role coloring, and audio-routing preferences (`ROUTE: AUTO | SING | KEEP`).
* **Read-Only Benchmarks & Honest Accounting:** Benchmarks must run under `ReadOnlyBenchmarkGuard`, never mutate historical frozen models or sealed goldens, compare identical folds/window budgets/coverage masks, and report regressions and negative results honestly. A valid research iteration may conclude that the current production control stays unchanged.
* **Independent Verifiable Commits & Pre-Push Gate:** Separate infrastructure, alignment hypotheses, stem-routing rendering, and Studio UI changes into independently verifiable commits. Always pass `uv run ruff check && uv run ruff format --check && uv run pytest` (and `npm test` in `no-rae-web/tests`) before pushing.
