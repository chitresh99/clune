# clune: working plan

Living design doc. CLAUDE.md states the goals; this file records how we are
building it, what we decided and why, and what comes next. Update it at the end
of every step so it survives a context reset.

Status (2026-11-05): steps 1 and 2 done. Next: step 3, `clune locate`.

## Build order

CLAUDE.md lists eval generation as step 3. We inserted page mapping first,
because every eval question needs a gold page and locate produces it.

| # | Step | CLI | Output | Status |
|---|------|-----|--------|--------|
| 1 | Manifest + download | `clune manifest verify`, `clune download` | `data/manifest.resolved.json`, `data/raw/` | done |
| 2 | LaTeX parsing | `clune parse` | `data/parsed/{id}.json` | done |
| 3 | Page mapping | `clune locate` | `data/located/{id}.json` | next |
| 4 | Eval question generation + hand check | `clune gen-eval` | `data/eval/` | |
| 5 | Text pipeline + scoring end to end | `clune evaluate --pipeline text` | `results/` | |
| 6 | LaTeX pipeline | | | |
| 7 | Vision pipeline | | | |
| 8 | Full comparison + results table | | | |
| 9 | Demo UI | | | |
| 10 | README findings + failure analysis | | | |

Every stage is a CLI command, caches to disk, and can be rerun on its own.
Work happens on `main` with a commit per working stage, and nothing is pushed
unless asked.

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
  own scanner gives exact offsets for provenance.
- Provenance: every object keeps `loc = {file, line_start, line_end}` in the
  original source tree. Flattening `\input` records a `(file, line)` origin per
  line. This is what synctex needs if we ever use it.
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
- Float kind follows the label prefix when the float's own labels agree
  (`fig:`/`figure:` vs `tab:`/`table:`/`tbl:`); otherwise it follows the
  environment, or the `\captionof{type}`. This was requested in review, because
  e.g. InstructGPT puts 16 `tab:` prompt tables inside `figure` environments.
  `kind_source` records which rule applied.
- The PDF still prints those as "Figure N", because the counter follows the
  environment. So floats also store `printed_kind` + `number`, the caption number
  the PDF shows. `\caption*` is unnumbered. `longtable` steps the table counter
  even without a caption (InstructGPT's Tables 4 and 5). Locate must match on
  `printed_kind`/`number`, not on `kind`.
- Floats with several captions are split into one object per caption. The split
  uses the minipage/`\parbox` boxes when each caption has its own box; otherwise
  it splits by position and warns `multiple_captions`.
- PPO (1707.06347): the arXiv e-print is a one-page wrapper around
  `\includepdf{ppo-min.pdf}`. It is kept in the corpus with
  `source_kind = "pdf_only"`: text and vision pipelines can index it, but it gets
  no LaTeX-derived eval questions.
- `katex_ok` exists on equations and is `null` for now. A later pass will
  render `latex_expanded` with KaTeX and fill it (the demo UI depends on it).

### Verification of step 2
Cross-checked against the arXiv PDFs with pymupdf text extraction, using an
ad hoc script that was not committed. It should become a test or CLI check in
step 3.
- For all 11 LaTeX papers, the set of printed Figure and Table numbers equals the
  PDF's (CAI checked by hand, since its captions put "Figure N" alone on a line).
- The last printed equation number matches the PDF for every paper with numbered
  equations: DPO 22, IPO 17, KTO 10, DeepSeekMath 21, ORPO 33, InstructGPT 2,
  Christiano 1, SimPO 7. Other "(N)" strings in the PDFs were prose ("process
  (3)") or table cells.

## Parsed schema: `data/parsed/{id}.json`

```
ParsedPaper
  arxiv_id, version
  parser_version          bump when output changes; the cache key with source_sha256
  source_sha256           sha256 of the e-print archive
  source_kind             "latex" | "pdf_only"
  main_tex, files[]       files actually inlined, in order
  abstract
  macros{name: {n_args, default, body, kind, left, right}}
  sections[]  {number ("3.1" | "A.2" | null for \section*), title, level 1-3,
               in_appendix, text (raw LaTeX up to next heading), loc}
  equations[] {id "eq-0007", env ("align", "equation*", "\\[", "$$", ...),
               labels[], latex_raw, latex_expanded,
               number ("7" | "13, 14" | null), number_source ("auto" |
               "subequations" | "tag" | "none" | "mixed"),
               numbers[] {number, source, label, row},
               katex_ok (null), section_number, section_title, in_appendix,
               context_before, context_after (raw LaTeX, about 700/500 chars,
               clipped at headings), loc}
  figures[]   {id "fig-003", env, kind_source ("env" | "label"),
               printed_kind ("figure" | "table" | null), number,
               labels[], caption, caption_expanded,
               graphics[] {path as written, file resolved or null},
               subfigures[] {caption, caption_expanded, label, graphics[]},
               has_tikz, section_number, section_title, in_appendix, loc}
  tables[]    {id "tab-002", env, kind_source, printed_kind, number, labels[],
               caption, caption_expanded, latex_raw (body minus labels),
               section_number, section_title, in_appendix, loc}
  warnings[]  {code, message, file, line}
loc = {file (relative to source root), line_start, line_end}  (1-based)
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

## Step 3 design: `clune locate`

Goal: for every equation, figure and table, find the 1-based physical page in
the arXiv PDF (`data/raw/pdf/{id}.pdf`) and, when possible, a bbox. Record the
method and a confidence for each.

Output: `data/located/{id}.json`, a separate stage so `data/parsed` is never
rewritten. Cache key: parsed `parser_version` + `source_sha256` + PDF sha256 +
`LOCATOR_VERSION`.

```
LocatedPaper
  arxiv_id, version, locator_version, pdf_sha256, n_pages
  objects{object_id: {
      page | null, bbox [x0,y0,x1,y1] in PDF points | null,
      method ("number_anchor" | "caption_anchor" | "fuzzy_text" |
              "synctex" | "neighbors" | "none"),
      confidence 0..1,
      candidates[] {page, score, method}      for debugging ambiguous cases
  }}
  stats {by_method, by_kind, unlocated, order_violations}
```

Methods, tried in this order:
1. **number_anchor** (numbered equations). Use pymupdf `get_text("dict")`
   spans. Look for a span whose text is exactly `(N)` (with `numbers[].number`),
   sitting near the right edge of its text column with nothing to its right on
   that line. Cross-references like "Eq. (7)" in running text fail the
   alone-at-right-edge test. bbox: the number's line band across the column,
   grown to the adjacent lines of math. Multi-row aligns have one anchor per
   row; their bbox is the union. Confidence high when exactly one candidate.
2. **caption_anchor** (floats). Match a line starting with
   `{Figure|Table} {number}` followed by `:`/`.`/`|` or end of line, using
   `printed_kind`/`number` (not `kind`). Then confirm by fuzzy-matching the
   first ~80 chars of `caption_expanded` (LaTeX stripped to plain text) against
   the following text. bbox for figures: image blocks and vector drawings between
   the caption and the previous text block in the same column. For tables: the
   block region adjacent to the caption (tables put the caption above, figures
   below).
3. **fuzzy_text** (unnumbered equations, uncaptioned floats). Convert
   `latex_expanded` to a plain token sequence (identifiers, Greek letters to
   Unicode, operators). Slide over page text with rapidfuzz `partial_ratio`, and
   also fuzzy-match the last sentence of `context_before` and the first of
   `context_after`, which are ordinary prose and match well. Score = combined.
   Confidence is the score margin over the runner-up page.
4. **neighbors**. Objects come in document order, and pages are monotone in
   document order, apart from floats, which can move forward a page or two.
   An object not located above is bounded by its nearest located predecessor
   and successor. If both bounds give the same page, use that page with medium
   confidence; otherwise store the range in `candidates` and set page to null.
5. **synctex** (optional, off by default). No TeX is installed. If enabled
   later, recompile a copy of the source with `latexmk -pdf -synctex=1` in a
   sandbox. Never use arXiv's compile; our TeX Live version can paginate
   differently. Map `loc` (file, line) to (page, box) with `synctex view`, and
   accept a result only if the arXiv PDF page passes method 3's text check for
   that object. Use it to break ties, not as ground truth.

Checks built into the command:
- Order: report located pages that go backwards in document order (allowing
  float drift).
- Coverage: per method and kind, printed by the CLI, like `clune parse`'s
  summary.
- Ported PDF number cross-check (from step 2's verification) as a test against
  the real corpus, skipped when `data/raw` is absent.

`pdf_only` papers are skipped (no objects). The eval generator only uses
objects with confidence at or above a threshold (start at 0.8, tune on the hand
check).

Tests: build synthetic PDFs with pymupdf, using two-column text, a
right-aligned "(3)", an in-text "Eq. (3)" decoy, a "Figure 2:" caption with an
image block, and an equation that spills to the next page. These run offline
and need no TeX.

## Known limitations and open questions
- A label on a starred env (DPO's `eq:gradient` on `multline*`) gets no number.
  In LaTeX, `\ref` would silently point at the previous number. It is kept in
  `labels`; eval should not use it as a number-bearing gold.
- About 11 of InstructGPT's 34 figures are text-only boxes (model samples, no
  graphics). The vision pipeline can still retrieve them. The figure question
  generator should maybe skip figures with `graphics == [] and not has_tikz`.
- Equations opened through macros (`\be`...`\ee`) are flagged, not extracted.
  CAI defines them but does not use them.
- `\thefigure`/`\thetable` redefinitions and `\numberwithin{figure}` only warn.
  None occur in the seeds.
- Inside `verbatim`, a `%` is wrongly treated as a comment. That is harmless for
  our purposes.
- 2309.00267 ships an unused `math_commands.tex`. Only files reached by `\input`
  are read, which is correct.
- Seed corpus is 12 papers; CLAUDE.md targets 50 to 80. Expanding it is not yet
  scheduled. Parser warnings on new papers will show what to fix next.
