# clune: working plan

Living design doc. CLAUDE.md states the goals; this file records how we are
building it, what we decided and why, and what comes next. Update it at the end
of every step so it survives a context reset.

Status (2026-11-05): steps 1–3 done. Step 4 in progress: `clune gen-eval` is
built and the second dry run (DPO + KTO, 20 sources) is reviewed below, after
the review fixes (shared-equation alternatives, qualitative-example filter,
word-fusion fix, `answer_in_caption`). Next: hand check, then the full run.

## Build order

CLAUDE.md lists eval generation as step 3. We inserted page mapping first,
because every eval question needs a gold page and locate produces it.

| # | Step | CLI | Output | Status |
|---|------|-----|--------|--------|
| 1 | Manifest + download | `clune manifest verify`, `clune download` | `data/manifest.resolved.json`, `data/raw/` | done |
| 2 | LaTeX parsing | `clune parse`, `clune check` | `data/parsed/{id}.json` | done |
| 3 | Page mapping | `clune locate` | `data/located/{id}.json` | done |
| 4 | Eval question generation + hand check | `clune gen-eval` | `data/eval/{run}/` | in progress |
| 5 | Text pipeline + scoring end to end | `clune evaluate --pipeline text` | `results/` | |
| 6 | LaTeX pipeline | | | |
| 7 | Vision pipeline | | | |
| 8 | Full comparison + results table | | | |
| 9 | Demo UI | | | |
| 10 | README findings + failure analysis | | | |

Every stage is a CLI command, caches to disk, and can be rerun on its own.
Work happens on `main` with a commit per working stage, and nothing is pushed
unless asked. Run order for a fresh checkout:
`clune manifest verify` → `clune download` → `clune parse` → `clune check` →
`clune locate` → `clune gen-eval`.

## Decisions so far

### Step 1 (manifest + download)
- `data/manifest.csv` is hand-edited (`arxiv_id,title,reason`). Titles are short
  human names like "PPO", so verification uses fuzzy token matching plus an
  acronym check. Threshold is 70; anything below needs an explicit
  `--accept <id>` after a human has looked at it.
- Versions are pinned in `manifest.resolved.json`, so all later stages are
  reproducible against a fixed arXiv version.
- Downloads are rate-limited (3 s gap, retries with backoff on 429/5xx). Source
  format is detected from content, not headers. Tar extraction is hardened: no
  links, no absolute or `..` paths, and caps on file count and size.
- `data/raw/download_log.jsonl` is append-only. The latest ok record per id,
  checked by sha256, is the cache.
- LLM provider is Gemini (`google-genai`, `GOOGLE_API_KEY`). See step 4 for the
  model.

### Step 2 (LaTeX parsing)
- The parser is string-level with no TeX engine (no TeX toolchain is installed
  on this machine). pylatexenc is a dependency but not used by the parser; our
  own scanner gives exact offsets for provenance. (Locate does use pylatexenc,
  to turn LaTeX into plain text for fuzzy matching.)
- Provenance: every object keeps `loc = {file, line_start, line_end}` in the
  original source tree. Flattening `\input` records a `(file, line)` origin per
  line. Every object also has `offset`, its start in the flattened source, which
  gives a total document order across files; locate depends on it.
- Problems never raise. They become coded warnings, so a corpus run always
  completes and the counts show where the parser is weak.
- Macros: `\newcommand` family (optional-arg defaults), `\def` with undelimited
  params, `\let`, `\DeclareMathOperator(*)`, `\DeclarePairedDelimiter` (plain,
  `*` gives `\left..\right`, `[\big]` gives `\bigl..\bigr`). Macros are read from
  the `.tex` tree only. Local `.sty` files in this corpus are venue styles, not
  math macros. `@` names and structural names (`\label`, `\caption`,
  `\section`, ...) are never expanded.
- Equations: stored once per display environment, not once per align row.
  `latex_raw` is the body as written minus `\label`, `\nonumber` and `\notag`.
  `latex_expanded` also expands macros, drops `\tag`, and collapses whitespace.
  Labels live in `labels` and in `numbers[].label`.
- Equation numbers follow LaTeX/amsmath. There is one number per row in
  multi-row envs, and a trailing `\\` does not add a row. `\nonumber`/`\notag`
  suppress a number; `\tag` overrides it without stepping the counter. Starred
  envs, `\[..\]` and `$$..$$` are unnumbered unless tagged. Subequations print as
  3a, 3b. `\numberwithin{equation}{section}` resets per section, so appendix
  equations print as A.1. `\setcounter`/`\addtocounter` and
  `\renewcommand{\theequation}` (with `\thesection`, `\arabic{equation}`, ...)
  are replayed in document order. Displays inside floats/tabular/algorithm are
  counted but not extracted.
- The appendix starts at `\appendix` or at `\begin{appendix}` /
  `\begin{appendices}`. IPO uses the environment form; the PDF check against
  "A Proofs" caught it.
- Float kind follows the label prefix when the float's own labels agree
  (`fig:`/`figure:` vs `tab:`/`table:`/`tbl:`); otherwise it follows the
  environment, or the `\captionof{type}`. This was requested in review, because
  e.g. InstructGPT puts 16 `tab:` prompt tables inside `figure` environments.
  `kind_source` records which rule applied.
- The PDF still prints those as "Figure N", because the counter follows the
  environment. So floats also store `printed_kind` + `number`, the caption number
  the PDF shows. `\caption*` is unnumbered. `longtable` steps the table counter
  even without a caption (InstructGPT's Tables 4 and 5). Locate matches on
  `printed_kind`/`number`, not on `kind`.
- Floats with several captions are split into one object per caption. The split
  uses the minipage/`\parbox` boxes when each caption has its own box; otherwise
  it splits by position and warns `multiple_captions`.
- PPO (1707.06347): the arXiv e-print is a one-page wrapper around
  `\includepdf{ppo-min.pdf}`. It is kept in the corpus with
  `source_kind = "pdf_only"`: text and vision pipelines can index it, but it gets
  no LaTeX-derived eval questions, and check/locate/gen-eval skip it.
- `katex_ok` exists on equations and is `null` for now. A later pass will
  render `latex_expanded` with KaTeX and fill it (the demo UI depends on it).

### Verification of step 2: `clune check`
`clune check` compares the parsed printed numbers with the PDF, using the same
anchor finders as locate. It exits 1 on any disagreement.
- Every printed equation number must be found as a right-aligned "(N)" anchor.
- The set of printed Figure and Table numbers must equal the PDF's caption rows.
- Right-aligned standalone "(k)" in the PDF that we did not produce are listed
  as information only (table cells look like this too).

Current result: all 11 LaTeX papers pass, with no extra numbers.

### Step 3 (page mapping): as built
Implemented in `src/clune/ingest/locate.py`. It stays close to the design below
(kept for reference), with these changes, each driven by a seed paper:
- **PDF model.** pymupdf lines are regrouped into visual *rows* (same baseline,
  same text block). Headings come out as two lines, "3" and "Preliminaries"; the
  same-block rule stops a `wrapfigure` caption fusing with the prose beside it
  (SimPO, DPO).
- **Sections are located too** (`heading_anchor`): a row of `number` + fuzzy
  title (macros expanded, spaces ignored), also matching "1.Introduction"
  (DeepSeekMath) and "Appendix A ...". Matches on a table-of-contents page (3 or
  more rows with dot leaders and page numbers, as in 2009.01325) are scored at
  half. Repeated identical headings (Christiano's two "giving feedback" blocks)
  get their matching rows in document order.
- **Equation anchors.** "(N)" must be the last span of its line, with a
  long text line ending at the same x (right-aligned to the column). If it
  is within 20 pt of the previous span, the previous span's last token must
  have no letters or digits. That rejects "Eq. (7)" but accepts the display's
  closing "." (IPO). The "nothing to the right" test from the design was
  dropped: on two-column pages it saw the other column, and the
  last-span-of-line rule already covers it.
- **Caption anchors** match "Figure N" / "Table N" + `:`, `.` or `|`
  (DeepSeekMath uses `|`). Without punctuation they count only if "Figure N" is
  its own line or span (CAI). That rejects prose such as "Table 5 demonstrates".
  Score = 0.5 + 0.5 × fuzzy caption similarity (0.4 base without punctuation).
- **Fuzzy fallback.** For unnumbered equations: the last 120 chars of
  `context_before` and the first 120 of `context_after`, matched per page with
  whitespace removed (IPO's PDF drops inter-word spaces). This is averaged with
  a "math signature" match when the equation has 20 or more letters, digits or
  Greek letters. The signature is those characters only, which survive PDF math
  extraction; it settles page-boundary cases. Uncaptioned tables use their cell
  text (minus the longtable column spec). Max score 0.9 (tables 0.8), so fuzzy
  never outranks an anchor.
- **Resolution: a dynamic program, not "longest non-decreasing subsequence".**
  Sections, equations and longtables ("flow") are placed jointly so pages never
  decrease in document order, maximising total score. Forward/backward
  max-marginals give, for each object, the best total with it on its chosen
  page versus on any other page or skipped. Confidence =
  `score × clamp((best − alternative) / 0.3, 0, 1)`. So order can confirm an
  ambiguous match, and a strong match that contradicts order loses confidence.
- **Floats.** Never before the preceding flow object's page, with no upper
  bound. Within one printed kind they go through the same DP in printed-number
  order. Exception: a unique caption match with score ≥ 0.9 is taken as is,
  because SimPO really prints Table 8 (p18) before Table 7 (p19).
- **No candidate:** a flow object whose neighbours pin a single page gets
  `neighbors` with confidence 0.6; otherwise page null, method `none`, and the
  page range as candidates.
- **synctex** is not implemented (no TeX installed), and so far nothing needs it.
- bboxes are approximate. Equations: the number plus adjacent non-prose lines
  in the column (prose rows are 60+ chars). Floats: the caption block plus the
  graphics and non-prose rows on its closer side, bounded by the nearest prose.
  Fuzzy and neighbour placements have no bbox.

#### Step 3 results (all seeds, `clune locate --lowest 10`)
High confidence = confidence ≥ 0.8.

| paper | high / total | equations | figures | tables | sections |
|---|---|---|---|---|---|
| 1706.03741 Christiano | 37/38 (97%) | 3/4 | 6/6 | – | 28/28 |
| 1707.06347 PPO | skipped (pdf_only) | | | | |
| 2009.01325 Summarize | 85/85 (100%) | 2/2 | 14/14 | 29/29 | 40/40 |
| 2203.02155 InstructGPT | 119/121 (98%) | 2/2 | 34/34 | 28/30 | 55/55 |
| 2212.08073 CAI | 51/51 (100%) | – | 12/12 | – | 39/39 |
| 2305.18290 DPO | 76/79 (96%) | 30/32 | 5/5 | 10/11 | 31/31 |
| 2309.00267 RLAIF | 76/77 (99%) | 4/5 | 6/6 | 24/24 | 42/42 |
| 2310.12036 IPO | 63/66 (95%) | 41/42 | 2/2 | – | 20/22 |
| 2402.01306 KTO | 75/79 (95%) | 42/46 | 6/6 | 6/6 | 21/21 |
| 2402.03300 DeepSeekMath | 74/74 (100%) | 21/21 | 7/7 | 10/10 | 36/36 |
| 2403.07691 ORPO | 69/69 (100%) | 18/18 | 12/12 | 7/7 | 32/32 |
| 2405.14734 SimPO | 64/64 (100%) | 12/12 | 8/8 | 20/20 | 24/24 |
| **all** | **789/803 (98%)** | | | | |

(locator_version 2. The `latex_to_plain` word-boundary fix in step 4 moved 27
confidences by under 0.02, changed no page, and lifted KTO eq-0042 from 0.795
to 0.801.)

No object is unlocated and there are no order violations. The 14 below 0.8
are mostly unnumbered equations at page breaks, or a restated equation that
appears on two pages (DPO eq-0015: p15 0.88 vs p16 0.88). The rest are the two
uncaptioned InstructGPT longtables (on the right pages, 26 and 30, next to
their headings, but with weak fuzzy scores) and DPO's uncaptioned rater-list
table.

Validation of the fuzzy fallback: on all 95 numbered equations that have a
"(N)" anchor, the fuzzy method alone (number hidden) picks the same page 94
times (99%), before any order constraints.

### Step 4 (eval generation): as built
Implemented in `src/clune/eval/` (`generate.py`, `llm.py`, `leakage.py`,
`equivalence.py`), with
the model settings in `src/clune/config.py`. Command: `clune gen-eval`
(`--id`, `--per-type`, `--seed`, `--run`, `--show`).
- **Model: `gemini-3.5-flash`.** The first choice, `gemini-3.8-flash`, and
  `gemini-3.7-flash` both returned repeated 503 "high demand" errors at build
  time; 3.5 Flash responded. The model is pinned (no "-latest") and lives only in
  `config.py`, with thinking level "low" and temperature 0.4. Changing any of
  these changes the cache key, so old responses are not reused.
- **Cache.** Every Gemini response is stored under `data/eval/cache/`, keyed on
  model, prompts and generation config. Reruns of the same run cost no API
  calls, and an interrupted run resumes where it stopped.
- **Rate limits.** Calls back off on 429 and 5xx and honour a server-requested
  retry delay. Observed on the free tier: the 20-call dry run took over 30
  minutes, mostly waiting on 503s and one 429 asking for about 16 minutes. A
  later 429 asked for 86395 s (a daily quota). A server-requested wait longer
  than `LLM_MAX_SERVER_WAIT_S` (1200 s) now raises `QuotaExhausted`: the run
  stops calling, writes what it has, counts the rest as `not_generated`, and
  exits 2; rerunning resumes from the cache. A full run of a few hundred
  questions should run unattended (overnight) or on a billed key.
- **Gold sources per type:**
  - `equation`, `paraphrased-math`: equations with located confidence ≥ 0.8.
    Source text is `latex_expanded` plus `context_before`/`context_after`.
    Equations with `labels` but no `numbers` (a label on a starred env) are
    skipped.
  - `figure`: figures with located confidence ≥ 0.8, using `caption_expanded`
    and context. Text-only figures (`graphics == [] and not has_tikz and not
    subfigures`) are skipped.
  - `table`: tables with located confidence ≥ 0.8, using the caption and cell
    text. Tables with fewer than 1 digit per 100 characters of LaTeX
    (`MIN_TABLE_DIGIT_DENSITY`) are skipped as `non_numeric_table`: prompt
    templates, labeler instructions, prose cells.
  - `text`: section paragraphs. These are **not** located objects. Each
    paragraph is pinned to a PDF page by fuzzy matching, and only kept when the
    match scores ≥ 0.85 (`TEXT_MIN_MATCH`). This is a weaker kind of gold label
    than an anchor, so text-question scores carry more label noise.
  - Sections whose titles match acknowledgements, author contributions,
    contributions, broader impact, ethics, reproducibility or limitations give
    no text questions.
  - **Qualitative examples are skipped** (`is_qualitative`): tables whose
    caption reads as sample outputs or judge verdicts ("Sample summaries ...",
    "Examples of evaluations ...", "GPT-4 chooses DPO over GT", "A case study
    ...", "An AlpacaEval 2 generation from ..."), and tables and text
    paragraphs in sections titled like "Random samples", "Sample Responses and
    GPT-4 Judgments", "Qualitative Analysis", "... Prompts". Free-text samples
    make poor gold: no values, and they look alike across papers. A section
    that measures judgments ("Validating GPT-4 judgments with human
    judgments") is kept, as is IPO's "Illustrative Examples" (toy math). Counts
    are reported as `skipped_sources` per paper.
- **Shared equations get alternative gold** (`eval/equivalence.py`). The KL
  objective, Bradley-Terry, the reward-model loss, the closed-form optimal
  policy and the DPO loss appear in several papers, so a question about one has
  several right answers. Each equation is canonicalized: layout, fonts, sizing,
  braces and expectation subscripts dropped; notation unified (pi_theta, pi^*,
  pi_r -> PI; pi_ref -> PIREF, pi_SFT kept distinct; r_phi, r^* -> R; y_w, y_1,
  y^+ -> YW; y_l, y_2, y^- -> YL; KL spellings; the coefficient in front of KL,
  beta or tau; a leading max_pi; plain (y|x)/(x,y) arguments). Two equations
  match when the canonical strings are equal (`exact`), or when the right-hand
  sides have the same multiset of math tokens, ignoring brackets and commas, and
  a fuzzy order ratio ≥ 80 (`fuzzy`). A character-level fuzzy ratio alone was
  tried first and rejected: at ≥ 92 it paired DPO with "DPO + margin γ", RFT
  with online RFT (π_sft vs π_θ), ORPO's odds ratio with the probability ratio,
  and ∂/∂u_a with ∂/∂u_b. The search runs over every located LaTeX paper, not
  just `--id`. Matches go into `gold_alternatives` (other papers, and
  restatements of the same equation elsewhere in the same paper). Over the 11
  LaTeX papers it finds 31 pairs, 21 of them across papers, all checked by eye.
  It cannot see PPO (pdf_only), so PPO's clipped objective is never an
  alternative.
- **Equation sampling is weighted toward unique equations**: weight
  1 / (1 + number of other papers that share the equation), with
  Efraimidis-Spirakis keys, so it stays deterministic per seed. Other types keep
  the plain seeded shuffle; that keeps their cache keys stable.
- **`answer_in_caption`** (figure questions): true when ≥ 70% of the answer's
  content words appear in the caption plus subfigure captions
  (`answer_caption_overlap` stores the share). Results can then separate
  caption-answerable figure questions, which text retrieval can answer, from
  plot-only ones.
- **Masking before generation.** Method names (the paper's own acronym and full
  name) are masked in the source text sent to the model, so it cannot copy them
  into the question.
- **Prompt rules** ask for one natural researcher-style sentence under 45 words,
  a short answer, no paper/method/author names, no printed numbers, and no
  "this paper"/"the authors"/"the figure" phrasing. The model may return
  `usable: false` when an object cannot support a good question of the
  requested type.
- **Leakage rules, enforced in code after generation.** A question is rejected
  if any rule fires, and every rule that fires is counted:
  - paper title
  - method acronym or full method name of any corpus paper (whole word,
    case-insensitive, also "DPO's" and "SimPO-trained")
  - author name
  - arXiv id, or the word "arxiv"
  - printed number: "Equation 3", "Fig. 2", "Table 1", "Section 4", "§4",
    "Appendix B", lemma/theorem/algorithm numbers, a bare "(5)", or `\ref` /
    `\label` text
  - math notation in a `paraphrased-math` question (`$`, `\`, `^`, `_`, `=`,
    Greek or math symbols)
  - near-duplicate of an already accepted question
- **Sampling.** `--per-type` sources per type per paper (default 2), chosen
  deterministically with `--seed` (default 0), so a run is reproducible.
- **Outputs** go to `data/eval/{run}/` (default run name `dry_run`), see the
  eval schema below.
- **`no_answer` rule** (added after the second dry run): a gold answer saying
  the object does not contain one ("not reported (denoted as '-')", "N/A",
  "-") rejects the question.
- **Fused words** ("andlog", "didthe"): the cause was `locate.latex_to_plain`.
  pylatexenc renders unknown or spacing macros (`\xspace`, `\newline`) as
  nothing and eats the following space, and it glues a control word onto the
  word before it (`and\log`, `\text{and}\log`) or after it (`\log of`). Fixed
  with a pre-pass that turns spacing macros into spaces and writes "~" at control
  word boundaries (pylatexenc ignores spaces in math mode but renders "~"). The
  eval prompts send raw LaTeX, not this text, and no fused word was found in the
  first dry run's prompts, questions or answers, so the earlier report probably
  came from this converter's output. It feeds paragraph length and page pinning
  for text questions, the figure caption overlap, and locate's fuzzy matching.
- Tests: `tests/test_leakage.py` covers each leakage rule, near-duplicate
  detection and masking. `tests/test_eval_sources.py` covers word boundaries in
  `latex_to_plain`, equation equivalence (positive and negative pairs taken from
  the corpus), the qualitative filter, caption overlap and weighted sampling.

#### Step 4 dry runs (DPO + KTO, `--per-type 2`, seed 0)
**Run 1** (gen_version 1): 20 attempted, 18 accepted, 2 `unusable` (the model
declined), 0 leakage rejections. Review found: shared equations (KL objective,
Bradley-Terry) with only one gold; sample-output and judge-verdict tables used
as sources (DPO's "GPT-4 chooses GT over DPO" table produced a question about
why the judge preferred one answer); reported fused words. All fixed above.

**Run 2** (gen_version 2, same prompts): 12 new API calls, 8 cache hits (the
figure, KTO table and text sources whose selection did not change); the rerun
after the no_answer rule made 0 calls.

| type | attempted | accepted | rejected |
|---|---|---|---|
| equation | 4 | 3 | 1 (other_method) |
| paraphrased-math | 4 | 4 | 0 |
| figure | 4 | 4 | 0 |
| table | 4 | 2 | 2 (other_method: "PPO"; no_answer) |
| text | 4 | 3 | 1 (unusable) |

- Sources skipped: DPO 8 qualitative tables + 1 qualitative section; KTO 1
  qualitative table. Table sources left: DPO 2 of 11 (its other tables are
  sample responses and GPT-4 judgments), KTO 5.
- Equation alternatives (gold-eligible equations / with a cross-paper
  equivalent / same-paper restatement only / links): DPO 29 / 8 / 2 / 25,
  KTO 41 / 5 / 2 / 16. Corpus-wide: 31 equivalent pairs, 21 across papers.
- Weighted sampling: 1 of the 8 sampled equations (DPO eq 11, the KL objective,
  also in IPO and KTO) has cross-paper alternatives, and it carries them as gold.
- `answer_in_caption`: all 4 figure questions false (overlap 0.10–0.56); their
  answers come from the discussion paragraphs, not the caption.
- Fused words in output: none.
- Observations for the hand check: KTO's Figure 3 question calls DPO "a
  popular reference-free implicit preference optimization method", a
  paraphrase the name rules cannot catch. Several questions say "the proposed
  method", which hints that the answer is the paper's own contribution. Long
  derivation rows (KTO's loss-neutrality expansion) give long, clumsy
  paraphrased-math questions.

## Parsed schema: `data/parsed/{id}.json` (parser_version 4)

```
ParsedPaper
  arxiv_id, version
  parser_version          bump when output changes; the cache key with source_sha256
  source_sha256           sha256 of the e-print archive
  source_kind             "latex" | "pdf_only"
  main_tex, files[]       files actually inlined, in order
  abstract
  macros{name: {n_args, default, body, kind, left, right}}
  sections[]  {id "sec-001", number ("3.1" | "A.2" | null for \section*), title,
               level 1-3, in_appendix, text (raw LaTeX up to next heading),
               offset, loc}
  equations[] {id "eq-0007", env ("align", "equation*", "\\[", "$$", ...),
               labels[], latex_raw, latex_expanded,
               number ("7" | "13, 14" | null), number_source ("auto" |
               "subequations" | "tag" | "none" | "mixed"),
               numbers[] {number, source, label, row},
               katex_ok (null), section_number, section_title, in_appendix,
               context_before, context_after (raw LaTeX, about 700/500 chars,
               clipped at headings), offset, loc}
  figures[]   {id "fig-003", env, kind_source ("env" | "label"),
               printed_kind ("figure" | "table" | null), number,
               labels[], caption, caption_expanded,
               graphics[] {path as written, file resolved or null},
               subfigures[] {caption, caption_expanded, label, graphics[]},
               has_tikz, section_number, section_title, in_appendix, offset, loc}
  tables[]    {id "tab-002", env, kind_source, printed_kind, number, labels[],
               caption, caption_expanded, latex_raw (body minus labels),
               section_number, section_title, in_appendix, offset, loc}
  warnings[]  {code, message, file, line}
loc = {file (relative to source root), line_start, line_end}  (1-based)
offset = start in the flattened source (total document order)
```

Object ids are per paper and in document order. The paper-qualified id used by
eval is `{arxiv_id}#{id}`. Ids are deterministic for a given parser_version, so
eval gold ids must be regenerated whenever parser_version changes.

### Warning codes
`missing_input`, `input_cycle`, `input_outside_root`, `input_too_deep`,
`source_too_large`, `unterminated_iffalse`, `macro_redefined`, `unsupported_def`
(delimited `\def` params), `macro_arg_missing`, `expansion_limit`,
`unbalanced_env`, `unterminated_env`, `no_document_env`, `missing_graphic`,
`figure_no_caption`, `table_no_caption`, `multiple_captions`,
`theequation_unsupported`, `float_numbering_custom`, `math_env_in_macro`
(e.g. `\be` = `\begin{equation}`; those equations are not extracted),
`includepdf`, `pdf_only`.

Current corpus warnings: PPO `pdf_only=1`; InstructGPT `table_no_caption=2`
(the two longtables); DPO `table_no_caption=1`; DeepSeekMath
`macro_redefined=3` (harmless: `\Re`, `\Im`, `\paragraphautorefname`). Others: 0.

## Located schema: `data/located/{id}.json` (locator_version 2)

```
LocatedPaper
  arxiv_id, version, locator_version, parser_version, source_sha256,
  pdf_sha256, n_pages
  objects{object_id ("eq-0007" | "fig-003" | "tab-002" | "sec-001"): {
      kind ("equation" | "figure" | "table" | "section"),
      label ("eq (7)", "Figure 3", "Figure 14 (stored as table)", "§3.1 ..."),
      page (1-based physical page) | null,
      bbox [x0, y0, x1, y1] in PDF points, top-left origin | null,
      method ("number_anchor" | "caption_anchor" | "heading_anchor" |
              "fuzzy_text" | "neighbors" | "none"),
      confidence 0..1,
      candidates[] {page, score, method, bbox}   only when confidence < 0.8
  }}
  stats {n_objects, high_confidence, unlocated, order_violations,
         by_method{}, by_kind{kind: [high, total]}}
```

Cache key: `locator_version` + `parser_version` + `source_sha256` +
`pdf_sha256`. Bump `LOCATOR_VERSION` when locate output changes; locate trusts
`parser_version` to signal parsed changes.

## Eval schema: `data/eval/{run}/`

```
questions.jsonl   one accepted question per line:
  id                 stable question id
  type               "equation" | "paraphrased-math" | "figure" | "table" | "text"
  question           the question text
  answer             short gold answer (a value, phrase or one sentence)
  answer_latex       gold LaTeX for equation types | null
  paper_id           arXiv id of the gold paper
  page               gold 1-based physical page
  object_id          gold object ("eq-0007", "fig-003", ...; paragraphs for text)
  object_label       human-readable label ("eq (7)", "Figure 3", ...)
  locate_confidence  confidence of the gold page
  locate_method      how the gold page was found
  bbox               gold region in PDF points | null
  paragraph          text questions: paragraph index in the section | null
  gold_alternatives  equation types: [{paper_id, object_id, page, confidence,
                     match ("exact" | "fuzzy")}], equivalent equations elsewhere
  answer_in_caption  figure questions: answer readable from the caption | null
  answer_caption_overlap  share of answer content words in the caption | null
  model, gen_version, cache_key
rejected.jsonl    rejected questions, with every leakage rule that fired
summary.json      model, papers, per_type, seed, sources available per paper,
                  attempted/accepted/rejected per type, rejections per rule,
                  API calls, cache hits, retries and token counts,
                  skipped_sources, equation_alternatives per paper,
                  figure_answer_in_caption counts, not_generated
```

The cache in `data/eval/cache/` is shared across runs.

## Step 3 design (original, kept for reference)

Goal: for every equation, figure and table, find the 1-based physical page in
the arXiv PDF (`data/raw/pdf/{id}.pdf`) and, when possible, a bbox. Record the
method and a confidence for each. The planned methods were: number anchors for
numbered equations; caption anchors on printed kind and number, confirmed by
fuzzy caption text; fuzzy text from the surrounding prose plus equation tokens;
neighbour bounds from document order; and optional synctex (recompile with
`latexmk -synctex=1` in a sandbox, accept only when the arXiv PDF page passes
the text check). See "Step 3 (page mapping): as built" for what changed.

## Step 4 pointers (original, kept for reference)
These were written before step 4 was built. "Step 4 (eval generation): as
built" supersedes them; the one deliberate departure is that text questions
use fuzzy-pinned paragraphs, not located objects.
- Only use objects with `located.confidence >= 0.8` as gold. The gold page is
  `located.page`, and the bbox, when present, is for the demo UI.
- Question source text: equations use `latex_expanded`, `context_before` and
  `context_after`; floats use `caption_expanded`; text questions use section
  `text`.
- Skip `pdf_only` papers, equations with `labels` but no `numbers` (a label on a
  starred env), and probably text-only figures
  (`graphics == [] and not has_tikz and not subfigures`).
- When choosing which object a question refers to, use `kind` (label-based),
  not `printed_kind`. When showing the user "Figure N", use `printed_kind` +
  `number`.

## Known limitations and open questions
- A label on a starred env (DPO's `eq:gradient` on `multline*`) gets no number.
  In LaTeX, `\ref` would silently point at the previous number. It is kept in
  `labels`; eval should not use it as a number-bearing gold.
- 11 of InstructGPT's 34 figures are text-only boxes (model samples, no
  graphics). The vision pipeline can still retrieve them.
- Equations opened through macros (`\be`...`\ee`) are flagged, not extracted.
  CAI defines them but does not use them.
- `\thefigure`/`\thetable` redefinitions and `\numberwithin{figure}` only warn.
  None occur in the seeds.
- Inside `verbatim`, a `%` is wrongly treated as a comment. That is harmless for
  our purposes.
- 2309.00267 ships an unused `math_commands.tex`. Only files reached by `\input`
  are read, which is correct.
- Locate bboxes are heuristic and unvalidated. Before the demo relies on them,
  hand-check a sample by rendering page crops.
- An equation whose rows break across a page gets one page: the one with its
  best-scoring number anchor (ties go to the earlier page). Its bbox covers only
  that page. Whether any seed has such an equation has not been checked.
- **Same-model bias.** All questions are written by one Gemini model. If Gemini
  also answers questions in the pipelines, answer-quality scores may be
  inflated. Retrieval scores are unaffected, since they only check the gold
  page and object. Consider answering with a different model, or report this
  caveat with the results.
- **Hand check pending.** CLAUDE.md requires hand-checking a random sample of 30
  questions and recording the pass rate. Not done yet; it gates the full run.
- **Paraphrased method names slip through.** The leakage rules match names,
  not descriptions ("a popular reference-free implicit preference
  optimization method" for DPO). The hand check should count these.
- **Text-question labels are weaker** than anchored labels (fuzzy page pinning
  at ≥ 0.85, not a located object). Report text-question results separately.
- Free-tier rate limits make a full generation run slow (see step 4). Plan it as
  an unattended run, or use a billed key.
- Seed corpus is 12 papers; CLAUDE.md targets 50 to 80. Expanding it is not yet
  scheduled. Warnings and `clune check` failures on new papers will show what to
  fix next.