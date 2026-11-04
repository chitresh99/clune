# clune: working plan

Living design doc. CLAUDE.md states the goals; this file records how we are
building it, what we decided and why, and what comes next. Update it at the end
of every step so it survives a context reset.

Status (2026-11-05): steps 1–3 done. Next: step 4, eval question generation.

## Build order

CLAUDE.md lists eval generation as step 3. We inserted page mapping first,
because every eval question needs a gold page and locate produces it.

| # | Step | CLI | Output | Status |
|---|------|-----|--------|--------|
| 1 | Manifest + download | `clune manifest verify`, `clune download` | `data/manifest.resolved.json`, `data/raw/` | done |
| 2 | LaTeX parsing | `clune parse`, `clune check` | `data/parsed/{id}.json` | done |
| 3 | Page mapping | `clune locate` | `data/located/{id}.json` | done |
| 4 | Eval question generation + hand check | `clune gen-eval` | `data/eval/` | next |
| 5 | Text pipeline + scoring end to end | `clune evaluate --pipeline text` | `results/` | |
| 6 | LaTeX pipeline | | | |
| 7 | Vision pipeline | | | |
| 8 | Full comparison + results table | | | |
| 9 | Demo UI | | | |
| 10 | README findings + failure analysis | | | |

Every stage is a CLI command, caches to disk, and can be rerun on its own.
Work happens on `main` with a commit per working stage, and nothing is pushed
unless asked. Run order for a fresh checkout:
`clune manifest verify` → `clune download` → `clune parse` → `clune check` → `clune locate`.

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
- LLM provider is Gemini (`google-genai`, `GOOGLE_API_KEY`).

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
  no LaTeX-derived eval questions, and check/locate skip it.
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
| 2402.01306 KTO | 74/79 (94%) | 41/46 | 6/6 | 6/6 | 21/21 |
| 2402.03300 DeepSeekMath | 74/74 (100%) | 21/21 | 7/7 | 10/10 | 36/36 |
| 2403.07691 ORPO | 69/69 (100%) | 18/18 | 12/12 | 7/7 | 32/32 |
| 2405.14734 SimPO | 64/64 (100%) | 12/12 | 8/8 | 20/20 | 24/24 |
| **all** | **788/803 (98%)** | | | | |

No object is unlocated and there are no order violations. The 15 below 0.8
are mostly unnumbered equations at page breaks, or a restated equation that
appears on two pages (DPO eq-0015: p15 0.88 vs p16 0.88). The rest are the two
uncaptioned InstructGPT longtables (on the right pages, 26 and 30, next to
their headings, but with weak fuzzy scores) and DPO's uncaptioned rater-list
table.

Validation of the fuzzy fallback: on all 95 numbered equations that have a
"(N)" anchor, the fuzzy method alone (number hidden) picks the same page 94
times (99%), before any order constraints.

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

## Located schema: `data/located/{id}.json` (locator_version 1)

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

## Step 3 design (original, kept for reference)

Goal: for every equation, figure and table, find the 1-based physical page in
the arXiv PDF (`data/raw/pdf/{id}.pdf`) and, when possible, a bbox. Record the
method and a confidence for each. The planned methods were: number anchors for
numbered equations; caption anchors on printed kind and number, confirmed by
fuzzy caption text; fuzzy text from the surrounding prose plus equation tokens;
neighbour bounds from document order; and optional synctex (recompile with
`latexmk -synctex=1` in a sandbox, accept only when the arXiv PDF page passes
the text check). See "Step 3 (page mapping): as built" for what changed.

## Step 4 pointers (eval generation)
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
- Seed corpus is 12 papers; CLAUDE.md targets 50 to 80. Expanding it is not yet
  scheduled. Warnings and `clune check` failures on new papers will show what to
  fix next.
