"""Shared settings. The LLM model name lives here and nowhere else."""

# Gemini model used for eval question generation. Pinned (not "-latest") so
# cached responses and the generated set stay reproducible.
GEMINI_MODEL = "gemini-3.5-flash"  # 3.7/3.8-flash returned sustained 503s on 2026-11-05
GEMINI_THINKING_LEVEL = "low"  # question writing needs little reasoning
GEMINI_TEMPERATURE = 0.4

# Rate limiting for API calls: minimum gap between requests, and retry policy
# for 429 / 5xx (exponential backoff with jitter, capped).
LLM_MIN_INTERVAL_S = 1.0
LLM_MAX_RETRIES = 8
LLM_BACKOFF_BASE_S = 2.0
LLM_BACKOFF_MAX_S = 90.0
# A 429 asking for a longer wait than this (a daily quota asked for 86395 s on
# 2026-11-05) stops the run instead of sleeping; rerun later to resume from cache.
LLM_MAX_SERVER_WAIT_S = 1200.0

# Eval generation
GOLD_MIN_CONFIDENCE = 0.8  # only located objects at or above this become gold

# Method names coined by corpus papers. A question naming any of them is
# rejected (see eval/leakage.py). Each paper's own names are also masked in
# the source text sent to the LLM. Keys are arXiv ids; extend as the corpus grows.
METHOD_NAMES: dict[str, list[str]] = {
    "1706.03741": [],
    "1707.06347": ["PPO", "Proximal Policy Optimization"],
    "2009.01325": [],
    "2203.02155": ["InstructGPT"],
    "2212.08073": ["Constitutional AI", "CAI"],
    "2305.18290": ["DPO", "Direct Preference Optimization"],
    "2309.00267": ["RLAIF", "d-RLAIF"],
    "2310.12036": ["IPO", "\\Psi PO", "ΨPO", "Psi-PO", "PsiPO", "Identity-PO", "Identity Preference Optimization"],
    "2402.01306": ["KTO", "HALO", "HALOs", "Kahneman-Tversky Optimization"],
    "2402.03300": ["GRPO", "DeepSeekMath", "Group Relative Policy Optimization"],
    "2403.07691": ["ORPO", "Odds Ratio Preference Optimization"],
    "2405.14734": ["SimPO", "Simple Preference Optimization"],
}
# If False, only the gold paper's own method names are rejected; a question
# may then mention a baseline coined by another corpus paper.
REJECT_OTHER_PAPER_METHODS = True
