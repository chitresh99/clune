"""Leakage rules and near-duplicate detection for eval questions."""

import pytest

from clune.eval.generate import _mask
from clune.eval.leakage import MASK, PaperFacts, check, check_answer, find_duplicates

DPO = PaperFacts(
    arxiv_id="2305.18290",
    title="Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    authors=["Rafael Rafailov", "Archit Sharma", "Eric Mitchell", "Stefano Ermon", "Chelsea Finn"],
    own_methods=["DPO", "Direct Preference Optimization"],
    other_methods=["PPO", "SimPO", "KTO", "Constitutional AI"],
)


@pytest.mark.parametrize(
    "q, rule",
    [
        ("Which loss does DPO minimize over preference pairs?", "own_method"),
        ("What does dpo's gradient weight by?", "own_method"),
        ("How do DPO-trained policies compare at temperature 0?", "own_method"),
        (f"What is the {MASK} objective?", "own_method"),
        ("Which objective is used in direct preference optimization?", "own_method"),
        ("How does the win rate compare to PPO?", "other_method"),
        ("Is a SimPO-style length normalization used?", "other_method"),
        ("What does the constitutional AI critique step use?", "other_method"),
        ("Why is your language model secretly a reward model?", "title"),
        ("Which result did Rafailov report for summarization?", "author"),
        ("What do Mitchell et al show?", "author"),
        ("What is shown in arXiv 2305.18290?", "arxiv_id"),
        ("What does Equation 4 compute?", "printed_number"),
        ("What does Eq. (4) compute?", "printed_number"),
        ("Which value is reported in Table 2 for TL;DR?", "printed_number"),
        ("What trend does Fig. 3 show?", "printed_number"),
        ("What is derived in Appendix A.2?", "printed_number"),
        ("What does Appendix B describe?", "printed_number"),
        ("What does Section 4 propose?", "printed_number"),
        ("Substituting into (7), what remains?", "printed_number"),
    ],
)
def test_rejects(q: str, rule: str) -> None:
    assert rule in check(q, "text", DPO)


@pytest.mark.parametrize(
    "q",
    [
        ("Which objective trains a policy directly on preference pairs with a logistic loss on "
        "log-probability ratios against a frozen reference model?"),
        ("At sampling temperature 0.25, what win rate against reference summaries does the "
        "offline method reach on news articles?"),
        "Which tables in the appendix report human study agreement?",  # word, no number
        "How does reward accuracy change with 2 epochs versus 1?",
        "Why do RLHF pipelines fit a reward model before policy optimization?",  # generic acronym
        "What happens when the model is browned out?",  # 'Brown' surname is case-sensitive
    ],
)
def test_accepts(q: str) -> None:
    assert check(q, "text", DPO) == []


def test_math_notation_only_for_paraphrased() -> None:
    q = "Which loss takes the log sigmoid of beta times a difference of log ratios, with π_ref?"
    assert "math_notation" in check(q, "paraphrased-math", DPO)
    assert "math_notation" not in check(q, "equation", DPO)
    words = "Which loss takes the log sigmoid of a scaled difference of two log ratios?"
    assert check(words, "paraphrased-math", DPO) == []


def test_find_duplicates() -> None:
    qs = [
        "What win rate does the method reach on news articles at temperature zero?",
        "What win rate does the method reach on news articles at temperature zero",
        "At temperature zero, what win rate does the method reach on news articles?",
        "Which objective is maximized with a KL penalty to the reference policy?",
    ]
    assert find_duplicates(qs) == {1: 0, 2: 0}


def test_mask() -> None:
    s = r"\textbf{{DPO} optimizes} via Direct Preference Optimization; DPO's loss; cDPO stays"
    out = _mask(s, ["DPO", "Direct Preference Optimization"])
    expected = r"\textbf{{M} optimizes} via M; M's loss; cDPO stays".replace("M", MASK)
    assert out == expected


@pytest.mark.parametrize(
    "answer, bad",
    [
        ("The human-human agreement is not reported (denoted as '-').", True),
        ("N/A", True),
        ("-", True),
        ("0.525 ± 0.037", False),
        ("Removing the reference model reduces win rate by 4 points.", False),
        ("Not only higher win rate but also shorter responses.", False),
    ],
)
def test_check_answer(answer: str, bad: bool) -> None:
    assert (check_answer(answer) == ["no_answer"]) is bad
