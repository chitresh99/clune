"""Eval source selection: plain-text conversion, equation equivalence,
qualitative-example filtering, caption overlap and weighted sampling."""

import pytest

from clune.eval.equivalence import EqRef, Match, canonical, compare, find_equivalents
from clune.eval.generate import Source, caption_overlap, is_qualitative, sample
from clune.ingest.locate import latex_to_plain

# ------------------------------------------------------------ latex_to_plain


@pytest.mark.parametrize(
    "latex, plain",
    [
        # These used to fuse: pylatexenc drops unknown/space macros and, with
        # strict spaces, the space after a control word.
        (r"the loss and\log of it", "the loss and log of it"),
        (r"$\text{and}\log p$", "and log p"),
        (r"what did\xspace the model do", "what did the model do"),
        (r"what did\newline the model do", "what did the model do"),
        (r"x and $\log p$ y", "x and log p y"),
        (r"ours\quad and theirs", "ours and theirs"),
        # Must not change
        (r"na\"ive caf\'e", "naïve café"),
        (r"Erd\H{o}s", "erdős"),
        (r"\textbf{D}PO is", "dpo is"),
        (r"50\% of the time", "50% of the time"),
        (r"see Fig.~\ref{fig:x} and", "see fig. and"),
    ],
)
def test_latex_to_plain_keeps_word_boundaries(latex: str, plain: str) -> None:
    assert latex_to_plain(latex) == plain


# ---------------------------------------------------------------- equivalence

DPO_LOSS = (
    r"\mathcal{L}_\text{DPO}(\pi_{\theta}; \pi_\text{ref}) = -\mathbb{E}_{(x, y_w, y_l)\sim "
    r"\mathcal{D}}\left[\log \sigma \left(\beta \log \frac{\pi_{\theta}(y_w\mid x)}"
    r"{\pi_\text{ref}(y_w\mid x)} - \beta \log \frac{\pi_{\theta}(y_l\mid x)}{\pi_\text{ref}(y_l\mid x)}\right)\right]"
)


@pytest.mark.parametrize(
    "a, b",
    [
        # KL-regularized objective: DPO vs IPO notation (tau, J(pi) =, no args)
        (
            (r"\max_{\pi_{\theta}} \mathbb{E}_{x\sim \mathcal{D}, y\sim \pi_{\theta}(y \mid x)}"
            r"\bigl[r_{\phi}(x, y)\bigr] - \beta\mathbb{D}_{\textrm{KL}}\bigl[\pi_{\theta}(y\mid x)"
            r"\mid \mid \pi_\text{ref}(y\mid x)\bigr]"),
            r"J(\pi)= \mathbb{E}_{\pi}[r(x,y)] - \tau \mathrm{KL}(\pi \,\|\, \pi_\text{ref})",
        ),
        # Optimal policy: pi_r vs pi^*, r vs r^*, \mid vs |
        (
            r"\pi_r(y\mid x) = \frac{1}{Z(x)}\pi_\text{ref}(y\mid x)\exp\left(\frac{1}{\beta}r(x, y)\right),",
            r"\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left(\frac{1}{\beta} r^*(x,y)\right)",
        ),
        # Reward-model loss: expectation subscript and sign placement differ
        (
            (r"\mathcal{L}_R(r_{\phi}, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l)\sim \mathcal{D}}"
            r"\bigl[\log \sigma(r_{\phi}(x, y_w)- r_{\phi}(x, y_l))\bigr]"),
            r"\mathcal{L}_R(r_\phi) = \mathbb{E}_{x,y_w,y_l \sim D}[- \log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))]",
        ),
        # y_1/y_2 vs y_w/y_l
        (
            r"p(y_1 \succ y_2) = \sigma(r(x, y_1) - r(x, y_2))",
            r"p(y_w \succ y_l) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))",
        ),
    ],
)
def test_equivalent(a: str, b: str) -> None:
    assert compare(canonical(a), canonical(b)) is not None


@pytest.mark.parametrize(
    "a, b",
    [
        # DPO vs DPO with a target margin gamma: one extra term
        (DPO_LOSS, DPO_LOSS.replace(r"\right)\right]", r" - \gamma\right)\right]")),
        # Sampling from pi_sft vs pi_theta changes the method (RFT vs online RFT)
        (
            r"\nabla J = \mathbb{E}[o \sim \pi_{sft}(O|q)] \frac{1}{|o|}\sum_t \mathbb{I}(o) \nabla \log \pi_\theta(o_t)",
            r"\nabla J = \mathbb{E}[o \sim \pi_{\theta}(O|q)] \frac{1}{|o|}\sum_t \mathbb{I}(o) \nabla \log \pi_\theta(o_t)",
        ),
        # Odds ratio vs probability ratio
        (
            r"\textbf{OR}_\theta(y_w, y_l) = \frac{\textbf{odds}_\theta(y_w|x)}{\textbf{odds}_\theta(y_l|x)}",
            r"\textbf{PR}_\theta(y_w, y_l) = \frac{P_\theta(y_w|x)}{P_\theta(y_l|x)}",
        ),
    ],
)
def test_not_equivalent(a: str, b: str) -> None:
    assert compare(canonical(a), canonical(b)) is None


def test_find_equivalents_skips_short_and_is_symmetric() -> None:
    eqs = [
        EqRef("A", "eq-1", 3, 1.0, canonical(DPO_LOSS)),
        EqRef("B", "eq-9", 7, 0.9, canonical(DPO_LOSS.replace(r"\pi_{\theta}", r"\pi_\theta"))),
        EqRef("A", "eq-2", 4, 1.0, canonical("x = y")),
        EqRef("C", "eq-5", 2, 1.0, canonical("x = y")),
    ]
    eq = find_equivalents(eqs)
    assert [m.other.object_id for m in eq[("A", "eq-1")]] == ["eq-9"]
    assert [m.other.object_id for m in eq[("B", "eq-9")]] == ["eq-1"]
    assert eq[("A", "eq-2")] == []  # too short to call "the same equation"


# ---------------------------------------------------------- qualitative filter


@pytest.mark.parametrize(
    "caption, section",
    [
        ("Sample summaries to a post from the TL;DR test set.", None),
        ("GPT-4 chooses DPO over GT. Sample responses to a prompt from the Anthropic-HH test set.", None),
        ("Examples of evaluations on the TL;DR dataset.", None),
        ("Qualitative examples showing the change in reward of the reward model.", None),
        ("An AlpacaEval 2 generation from the Mistral-Base model after training with DPO.", None),
        ("A case study on AlpacaEval 2 demonstrates better formatting.", None),
        ("Some table caption", "Sample Responses and GPT-4 Judgments"),
        ("Some table caption", "Random samples"),
        ("Some table caption", "Qualitative Analysis"),
    ],
)
def test_qualitative(caption: str, section: str | None) -> None:
    assert is_qualitative(caption, section)


@pytest.mark.parametrize(
    "caption, section",
    [
        (
            "Comparing human and GPT-4 win rates and per-judgment agreement on TL;DR summarization samples.",
            "Validating GPT-4 judgments with human judgments",
        ),
        ("Win rate as a function of the number of samples per prompt.", "Experiments"),
        ("Length-controlled win rate for the summarization task.", "Controlling for Response Length"),
        (None, "Sampled Loss for IPO"),
        (None, "Rejection Sampling Fine-tuning"),
        (None, "Illustrative Examples"),  # IPO's toy math examples, not model outputs
    ],
)
def test_not_qualitative(caption: str | None, section: str | None) -> None:
    assert not is_qualitative(caption, section)


# ------------------------------------------------------------ caption overlap


def test_caption_overlap() -> None:
    cap = "Win rate against reference summaries rises with temperature for the offline method."
    assert caption_overlap("Win rates rise with temperature.", cap) == 1.0
    assert caption_overlap("It stays flat below 0.25 and then drops sharply.", cap) < 0.3
    assert caption_overlap("", cap) == 0.0


# ------------------------------------------------------------------- sampling


def _src(oid: str, others: list[str]) -> Source:
    alts = [Match(EqRef(p, "eq-x", 1, 1.0, ""), "exact", 100.0) for p in others]
    return Source("equation", "P", oid, oid, 1, None, "number_anchor", 1.0, {}, alternatives=alts)


def test_sampling_prefers_unique_equations() -> None:
    unique = [_src(f"u{i}", []) for i in range(10)]
    shared = [_src(f"s{i}", ["Q", "R", "S"]) for i in range(10)]
    pools = {"equation": unique + shared, "paraphrased-math": unique + shared,
             "figure": [], "table": [], "text": []}
    picks = [s.object_id for seed in range(200) for s in sample(pools, 2, seed, "P")
             if s.qtype == "equation"]
    share_unique = sum(p.startswith("u") for p in picks) / len(picks)
    assert share_unique > 0.75  # weight 1 vs 1/4
    once = sample(pools, 2, 0, "P")
    assert once == sample(pools, 2, 0, "P")  # deterministic
    eq_ids = {s.object_id for s in once if s.qtype == "equation"}
    pm_ids = {s.object_id for s in once if s.qtype == "paraphrased-math"}
    assert not eq_ids & pm_ids
