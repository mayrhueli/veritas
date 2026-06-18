"""
Ablation study.

Conditions:
  1. full         — complete VERITAS pipeline
  2. no_critic    — critic agent removed
  3. no_validator — deterministic EF gate removed
  4. single_pass  — no regeneration loop (one attempt only)
  5. single_llm   — one LLM plays every role (no specialisation)

Every agent must earn its place empirically: report the EF delta attributable to each component,
with mean and std over n_repeats runs per condition.
"""