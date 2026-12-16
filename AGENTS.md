# AGENTS.md — notes for future sessions in this project

- Python: `.venv/bin/python` (3.12). Install list in README.md. API key is read at runtime by `src/keys.py`
  (env `GEMINI_API_KEY`, else `./.env`, else `~/Desktop/jevmem/.env`); never print or copy it.
- `~/Desktop/jevmem/data` is the user's earlier project: read-only source of LoCoMo / LongMemEval files. Do not write there.
- Every Gemini call goes through `src/gem.py` (sqlite cache in `cache/`; identical requests are free). Check spend with
  `.venv/bin/python -c "import sys; sys.path.insert(0,'src'); import gem; print(gem.spend())"`.
- Gotchas verified 2026-10-26:
  - `gemini-3.8-flash` rejects `thinking_level=minimal`; use `low`.
  - `gemini-embedding-2`: a list of strings returns ONE aggregated vector -> wrap each item in its own `Content`;
    `task_type` is ignored -> use text prefixes (`task: question answering | query: ...`, `title: none | text: ...`).
  - Send images via the Files API (`gem.ensure_uploaded`), not inline; inline multi-MB images collapse throughput.
  - Set an HTTP timeout on the genai client (done in gem.py) or long multimodal calls can hang forever.
  - `gemma-4-31b-it` is free but limited to 16k input tokens/min: use <=2 workers.
  - Implicit prefix caching works (84-100% hit after a warm-up request per shared history, up to 722k tokens):
    put the shared history first and the question last.
- Regenerate all report tables (no API calls): `.venv/bin/python scripts/make_tables.py` -> `results/TABLES.md`.
- Single-run differences of ~5 pp on <=100 questions can be pure decoding noise; replicate with `--seed 1`.
- gemini-2.5-flash-lite: thinking via budget (int; `thinking_level` -> 400); media resolution is per REQUEST and HIGH
  only applies to single-image requests (>=2 images -> 258 tok each); at T=0 without thinking it is deterministic
  (seeds change nothing). gem.generate lifts per-image Img.res into the request-level setting for 2.5 models.
- Phase-2 calls cap output at 2048 tokens (a JSON call once looped to 65k tokens). Do not `pkill -f` with patterns
  containing '|' (it is a regex alternation and kills unrelated runs).
- Phase-2 tables: `.venv/bin/python scripts/make_tables_p2.py` -> `results/TABLES_P2.md`.

## Phase 4 notes (held-out MemLens, cross-family models)
- MemLens (data/MemLens, CC-BY-4.0) is the HELD-OUT benchmark: do not tune prompts/index on it; its registration is
  RESEARCH_LOG P4-D2. Loader: src/data_memlens.py (one Episode per question; gold = answer-session rounds with a
  has_answer turn or a needle image). Judge: official prompts (data/MemLens/judge_prompts) via mm2.memlens_judge.
- Cross-family models go through gem.generate_or (OpenRouter, text only, cached like generate; key OPENROUTER_API_KEY,
  user's limit $50). Aliases in run_mm2/select_eval: qwen, qwent, gpt5m, gpt5, qwenvl, ds.
- mm2.llm() routes model names containing '/' to OpenRouter; Gemini cache keys are unchanged.
- MemEye scenario-level statistics: scripts/cluster_stats.py. Index visibility: results/index_visibility.txt.

## Phase 5 notes (mechanism study)
- MemLens dev/test split for new mechanisms: results/memlens_p5_split.json; the TEST part was used once (P5-D8/D9).
- Reader modes in run_mm2: eva/evar (session notes), evau/evaur (round notes), readn (round notes + all raw rounds);
  selectors: sess:k, gran:k, granf:k, toc38s:N (session closure), toc38n:N:w. --snippet 600, --snippet_mode head|query|gist.
- VGS is evaluated by combining per-question outputs with scripts/gate_eval.py and results/p5/visibility_hat.json.

## Phase 6 notes
- run_mm2 stores a question whose reading OR judging raised as {"error": ..., "score": 0, "pred": ""}. Always check the
  'errors' count before using a result file (gate_eval/route_eval/p6_confirm now refuse files with failed records).
  The OpenRouter key expired once (401) and silently zeroed many MemLens judgments (RESEARCH_LOG P6-D6).
- Explicit context caching: gem.generate(cache_prefix=...), mm2.XCACHE / run_mm2 --xcache; creations are logged with
  tag 'xcache:create' (prompt tokens + storage_usd). --fresh_sel draws a new QSS selection (bypasses the local cache).
- Set-ness router labels: results/p6/setness.json (scripts/setness.py). Visibility estimates at 64k:
  results/p6/visibility_hat_64k.json.

## Phase 7 notes
- Index compression: run_mm2 / select_eval --compact noassist,shortid,telegraph (mm2.NO_ASSIST / SHORT_IDS / TELEGRAPH).
  With shortid the selector answers r<k>; toc_select maps them back. For read+toc (index as reader context) use
  noassist,telegraph only, so that index lines and opened rounds share ids.
- gemini-3.8-flash: thinking_budget=0 is accepted but NOT honoured (thinking stays stochastic, ~1/3 of calls);
  'minimal' is rejected. Do not claim a no-thinking selector.
- Long histories: scripts/pool_scale.py (candidate-pool recall at 4k rounds); prefilter selector ptoc38:P:N.

## Phase 10 notes
- ACL paper: `paper_acl/` (official acl.sty from acl-org/acl-style-files); build with `cd paper_acl && ../tools/tectonic -X compile main.tex`.
  Main text must end by page 8 (Limitations/Ethics/References/Appendix do not count); a half-page main-figure placeholder sits at the top of page 3.
- Unified gated results are composed offline by `scripts/p10_unified.py` (no API calls).
- VisualMem: loader `src/data_visualmem.py` (bench `visualmem`, exact-letter scoring); images fetched by HTTP range requests from the
  HF zip with `scripts/p10_fetch_visualmem.py` (`src/remotezip.py`). Inclusion criterion is in RESEARCH_LOG P10-D0.
- If Gemini returns 400 FAILED_PRECONDITION "User location is not supported", the machine's network location is the cause; runs stall.

## Phase 11 notes (external memory systems)
- Baseline environments: `.venv_bl` (SimpleMem / Omni-SimpleMem, unified package in baselines/SimpleMem, lancedb pinned
  0.25.3, google-genai 2.33.0) and `.venv_mirix` (mirix 0.1.5). Runners: scripts/p11_baselines.py (use --threads for
  Omni; HF_HUB_OFFLINE=1), scripts/p11_mirix.py + scripts/p11_read_ctx.py; tables/figure: scripts/p11_table.py.
- MIRIX gotchas: it DELETES uploaded files (pass copies, delete_after_upload=False), ignores MIRIX_DIR (set HOME per
  history), needs gemini-embedding-001, cannot parse Gemini 3 responses, declares MIME from the file extension, posts
  without timeouts and hangs; on long MemLens sessions it costs ~$0.25 per session. Cap spend before running it again.
- Never pkill with a pattern that also appears in the launching command line (it kills the tool's own shell).

## Phase 12 notes
- The gem response/embedding caches (cache/gen.sqlite, cache/emb.sqlite) were deleted after phase 12 at the user's
  request: any new analysis that needs model calls will be charged again. Results and cost logs are in results/.
- httpcore2 (openai>=3) uses truststore on macOS, which can hang during concurrent TLS handshakes: set SSL_CERT_FILE to
  certifi's bundle. mem0/TeleMem route every LLM call to OpenRouter whenever OPENROUTER_API_KEY is set.
- Quote paths in shell scripts (the project path contains a space). OpenRouter key lives in the project .env
  (git is not used here; keep .env private).

## Phase 13 notes (latency, standard metrics)
- Latency runs: `P13_LATENCY=1 P13_QIDS=<json list>` for scripts/p12_*.py (outputs in results/p13/latency/<bench>/),
  `--out` for p11_baselines.py, `--out/--home_root` for p11_mirix.py and `--ctx/--out/--nojudge` for p11_read_ctx.py;
  run_mm2 records t_select_s / t_read_s and a warm flag. Compose with scripts/p13_latency.py (medians; a request
  already issued by another condition is served from the local cache in 0 s and takes the fresh latency).
- Retrieval-only re-runs of V-Mem / MMA: `P13_RETRIEVAL_ONLY=1 ... --readers none` (results/p13/retrieval/).
- Standard metrics: scripts/p13_metrics.py (no API calls); tables: scripts/p13_table.py [latency]; figures:
  scripts/make_figures_p13.py main and make_figures_p13_app.py (paper_acl/figures/*.pdf).
- The reinstalled .venv_bl needs `tantivy` for SimpleMem's keyword index (otherwise it silently skips keyword search).
- Install with `pip install --uploaded-prior-to <date>` (pip >= 26) to respect the 7-day rule.

## Phase 14 notes (story lock, review responses)
- Strong widened path = plain RAG@40: `STRONG_DEFER = False` (scripts/p11_analyze.py) and `DEFER = False`
  (scripts/p10_unified.py). Do not reintroduce the deferral without giving RAG@40 the same fallback.
- Re-runs with regenerated captions live in results/p14/runs/<bench>/ (v2); the v1 per-question files in results/mm2
  stay the source of Table 1 (main table). Visibility estimates for v2: results/p14/vhat_<bench>.json (scripts/p14_vhat.py).
- Analyses (no API calls): scripts/p14_gate.py [--v2] [--strong] -> results/p14/gate*.json; scripts/p14_tables.py
  [gate] -> tab_ablation.tex / tab_gate.tex; scripts/p14_ids_v2.py + scripts/p14_read_ids.py (reading given round
  lists, resumable) for the ranking/cosine controls.
- run_mm2 --toc_mode text|cap (index content ablation); select_eval output names now carry the benchmark prefix for
  non-MemEye benchmarks (results/mm2/select_eval_visualmem_*.json).
- Full-context reading with gemini-3.8-flash on VisualMem costs ~$107 per run (217k tokens per question, implicit
  caching ~7%): never re-run it without an explicit cache or a budget check.

## Phase 15 notes
- The user will confirm when the project is finished: until then do NOT delete virtual environments, caches, or
  baseline stores (.venv_bl was removed after phase 13 and is not reinstalled; .venv_mirix was reinstalled in phase 15).
- MIRIX with hangs: scripts/p15_mirix_driver.py runs scripts/p11_mirix.py --direct per history and restarts it after a
  hung add (resumes from <home>/ADDED; a session that hangs twice is skipped, see <home>/HUNG).
- Table 10 (tab_std): answer metrics for all methods, evidence metrics only for methods that return raw rounds.
- Table style (phase 15): colours hME/hML/hVM (benchmark headers), hHead (generic headers), hOurs via \oursrow,
  dA-dD (drop shades) defined in paper_acl/main.tex; captions go BELOW tables with a bold lead sentence.
  xcolor needs the table option before acl.sty loads it: \PassOptionsToPackage{table}{xcolor} at the top of main.tex.
- Figure 1 = paper_acl/sections/fig_overview.tex (TikZ, 16 cm wide); test it standalone in /tmp before compiling.

## Phase 16 notes (user-polished paper)
- The user's latest paper is `paper_acl/main_polished.tex` (+ `sections_polished/`, `figures_polished/`); edit and build
  that one. Its Figure 1 (RAG vs full context, RAG@30 for multimodal) comes from `paper_acl/figure_sources/rag_motivation/`.
- `mm2.memlens_judge` returns score 0 without an error when the judge text lacks `"answer_score"`, and
  `scripts/p14_read_ids.py` does not store judge rationales: check cached judge outputs (gem._gen_cache) before trusting a
  MemLens drop. The RAG@30 MemLens run was checked this way (all 150 judgments well-formed).
- Two strong-reader MemEye RAG@40 runs exist: 0.741 (phase 2; Tables 5 and 8, Fig. 3a, Fig. 7, judge check; its
  per-question file was overwritten) and 0.749 (phase 6; Table 1 and later tables, current file).
- Figure 1 (RAG vs full context, gemini-3.8-flash): edit paper_acl/figure_sources/rag_motivation/make_figure.py, run it
  with .venv, then copy rag_motivation.pdf into paper_acl/figures_polished/ (the old diamond design is make_figure_v1_diamonds.py).
- Intro structure fixed with the user (2026-11-16): memory -> RAG strong on text (Fig. 1) -> not on multimodal (Fig. 1,
  k=40 caveat for MemLens) -> main reason (evidence sets, low-similarity images) -> VGS -> three contributions.
- Phase 16: image-anchored index = `--index iac [--iac_kw 12 --iac_b 20]` in run_mm2 / select_eval (mm2.INDEX_MODE).
  select_eval output names do not encode the caption version: back up results/mm2/select_eval_*.json before re-running
  a condition (phase-16 outputs live in results/p16/sel/). The OpenRouter key expired on 2026-11-19 (401): MemLens
  judging needs a new key from the user.
- Phase 16 final: the paper's only VGS is the compact-index VGS (strong widened path = QSS U cosine top-40, `tocu:40:40`).
  Regenerate its numbers with `scripts/p16_paper.py stats|figs|tables|ablation|extras` (no API calls); inputs in
  results/p16/final, v_hat in results/p16/vhat_compact_*.json, ranks in results/p16/ranks_*.json.

## Phase 16 final revision notes (2026-11-21)
- Paper = `paper_acl/main_polished.tex` (+ `sections_polished/`, `figures_polished/`). VGS in the paper: compact index,
  HISTORY-level visibility gate (H(h) >= 0.45, `scripts/p16_hvis.py`, `scripts/p16_compose.py` GATE="history"), strong widened
  path = QSS U cosine top-40. Regenerate in this order (no API calls): `scripts/p16_paper.py all`, `scripts/p16_paper.py
  ablation`, `scripts/p16_final.py all` (main table, Table 2, routing/swap/retrieval/std/systems tables, cost + baseline
  figures). Never run `p16_paper.py tables` or `extras` (old layouts; they overwrite tab_main / tab_gate / tab_std).
- Memory-system baselines (no MIRIX): `scripts/p16_run_baselines.sh <vmem|mma|telemem|simplemem|omni> <bench> <n>` with
  `scripts/p16_bl_env.sh` (v2 descriptions, MemLens 466, V-Mem top-20 rounds +/-1, MMA 80 entries, ledgers in
  results/p16/budget/<bench>/, outputs results/p16/baselines/<bench>/<system>.jsonl). Do not edit the runner while it runs.
- Baseline pitfalls found in phase 16: Omni-SimpleMem appends to an existing run dir and silently skips text units when its
  embedder fails (grep its logs for "Text embedding empty"); SimpleMem loads a new 0.6B embedder per history (now shared;
  run it in threads, one process); TeleMem may spin at exit (os._exit added); kill ALL pool workers before a restart.
- MemEye reader prompt no longer contains the example phrase; a one-sentence prompt edit changed 40-58% of the MemEye
  answers, so MemEye differences below ~2 points are run-to-run noise. MemEye inputs of the paper: results/p16/final2/memeye.
- The machine has 24 GB RAM: at most one SimpleMem process plus light jobs at a time.

## Phase 17 notes (fourth benchmark, restructured paper; 2026-11-21)
- Fourth benchmark = CamRoll-yfcc20 (`src/data_camroll.py`, bench `camroll`, data in data/CamRoll + data/camroll_1024,
  exact-letter scoring). The Hugging Face hub client stalls on its large zips here: fetch with curl (resolve/main URLs).
  Chosen before any run; SMMBench / ATM-Bench / DMV-Bench were examined and not run (RESEARCH_LOG P17-D8, D9).
- Regenerate the paper (no API calls), in this order: `scripts/p17_analysis.py all`, `scripts/p17_final.py all` (the latter
  also writes the four-benchmark ablation tables; `scripts/p16_paper.py ablation` standalone writes three columns: do not use). Do not run `scripts/p16_final.py all/main` or `scripts/p16_paper.py all/figs/tables` any more:
  they write the three-benchmark layouts over tab_main / figures.
- Never edit a shell script while one of its instances is running (bash re-reads by byte offset); add a new script.
- `mm2.llm` gives OpenRouter reasoning models (gpt-5*, *thinking*) 8,192 output tokens; with 2,048 GPT-5-mini returned no
  JSON for 22% of selections.
- Baselines on CamRoll: SimpleMem / Omni-SimpleMem build one camera roll per thread; use as many threads as rolls.
- Phase 18: Table 1 has no re-rank row (appendix `tab_rerank.tex`) and carries relative-gain subscripts on the VGS row;
  Fig. 1 uses a 60-100 axis (`make_figure.py`; full-axis version `make_figure_v2_fullaxis.py`). An index-free strong reader
  was tested and rejected by a pre-stated rule (MemEye -3.5 points; RESEARCH_LOG P18-D1..D8); runs in results/p18/.

## Phase 23 notes (narrative revision after the collaborator's review, 2026-12-10)
- Source of the review: `docs/审稿交流意见/` (PDF; the user's replies are the red text). Story now: RAG is strong on text memory
  (recent work, Fig. 1a) -> it does not carry over to multimodal memory (ours) -> two limitations: (1) similarity retrieval limits
  access to the visual evidence a question needs, (2) short summaries leave out visual details -> VGS with two modules:
  GMI = Global Memory Index (index + selector + reading of the original rounds) and IVG = Index Visibility Gate. The user
  asked for three-letter module names so that ablations can name them; "QSS" is no longer used in the paper. Contributions =
  GMI, IVG, experiments. Do not go back to "multi-image evidence sets are the main reason" (the largest gain, VisualMem, is
  single-image location). Title since this revision: "Beyond Similarity Retrieval: Evidence Access in Multimodal Agent Memory".
- Caveats live in ONE place: Appendix A "Extended Limitations and Robustness Checks" (first appendix, right after the
  references; a section between Limitations and References would count against the 8 pages). The Limitations section is a
  short pointer to it. Do not spread hedges through the main text. Full-set recall is defined in the appendix only (Ablation
  Protocol). No p-values or bootstrap intervals (the user's decision); one paragraph is kept inside `\iffalse` in Appendix A.
- All accuracies in text, tables and figures are percentages, differences in points; Table 1 subscripts are absolute gains and
  Table 1 now has the hybrid and LLM-rerank rows (VGS is not best in two strong-reader cells). Table 2 is a ladder:
  RAG@40 -> + GMI -> + GMI + IVG.
- Figures: `scripts/p23_figures.py` (exact physical size, constrained layout, Okabe-Ito blue #0072B2 = RAG, vermillion #D55E00
  = VGS, hatched white = what RAG misses or a summary loses). Fig. 1 = three panels: (a) RAG vs full context; (b) evidence
  rounds outside the rounds RAG retrieves in (a), text and multimodal; (c) images vs descriptions on MemEye.
  Panel (b) text bars: `scripts/p23_text_ranks.py --memdelta <Mem-Delta checkout>` (no API calls; needs that project's data
  and cached gemini-embedding-2 vectors, which exist on the Windows machine only) -> `text_evidence_rank.csv`. At EQUAL
  budgets LoCoMo is close to CamRoll and MemEye (Table "Evidence rounds outside the top k"); the figure uses the budgets of
  panel (a). Panel (c) uses phase-1 numbers (REPORT.md 4.2 / RESEARCH_LOG D5, D7) stored in `representation_memeye.csv`; a
  re-run with the current reader prompt is still open.
- Open analyses that need the per-question files (not in a fresh clone): accuracy by question type, tokens per question, a
  real case study, and RAG vs full context on the questions with missed evidence. From the previous-version files in
  `paper_acl/figure_sources/rag_motivation/` that last gap is 25.5 (MemEye), 11.8 (MemLens, 150 q) and 28.7 (VisualMem)
  points, against about 3 on LoCoMo; recompute it from the current files before using it in the paper.
- Fixed while revising: the gate paragraph said any threshold between 0.35 and 0.55 gives the same routing; that holds for the
  development data only (VisualMem histories have H = 0.39-0.41).
- Tables, one look (2026-12-10): every table starts with `\tabfont` (`\small`, tabcolsep 3.4pt, arraystretch 1.04; defined in
  `main_polished.tex`) and is a `tabularx` at full width (`\textwidth` in `table*`, `\columnwidth` in `table`; `Y` = centred X
  column). No `\resizebox`, no grey header band. A header cell that names a benchmark carries that benchmark's tint
  (`\cME \cML \cVM \cCR`, `\cTX` for the two text benchmarks), whether it is a column head or a row head; the VGS / IVG row
  uses `\oursrow`; block titles inside a table are italic `\multicolumn` rows as in Table 2; vertical rules only between
  column groups. `tab_rerank.tex` was removed (its rows are in Table 1 and Table 3). Pages that hold only floats start at
  the top of the page (`\@fptop` etc. in the preamble).
- Page budget (after the prose revision of 2026-12-10): the main text ends on page 8 with about 60 lines to spare, so
  there is room for one or two appendix items (the longer-histories table, the selector-models table) if the user wants them
  in the main text. Check where the Conclusion ends after every edit of Sections 1-7.
- Overview figure (Figure 2): `sections_polished/fig_overview.tex`, TikZ, 16 x 8.7 cm. The user asked for the look of the
  MIRIX-2.0 overview (arXiv 2611.12068): records drawn as strips of cells, explicit links, filled boxes for model calls. Top
  row = the standard path (raw rounds, the index as one strip of cells per round, the selector, the evidence set as one
  node linked to its member rounds with their similarity ranks, the reader); bottom row = the Index Visibility Gate (kept
  and dropped words as filled and hatched cells) and the widened path. Only the visual idiom is borrowed; do not copy that
  figure's layout or elements. It keeps the example of the earlier figures (receipts of a Lisbon trip).
  `paper_acl/figure_sources/overview/` holds `overview_reference.png` (this figure at 420 dpi; re-export it after every
  edit) and a prompt for an image model that redraws it from that reference.
- Writing rules the user set on 2026-12-10 (references they named: HiPS, arXiv 2608.25329, for contributions and
  experiments; MIRIX-2.0 for the figure):
  - No explanatory parentheses in running text. Parentheses are for citations, first definitions of abbreviations, the
    numbering (1)/(2), and a few pointers. Write the explanation into the sentence or leave it out.
  - Few pointers: one per figure or table where it is discussed ("As shown in Table 1, ..."), and appendix pointers only
    where the evidence is nowhere in the main text.
  - Results do not recite numbers. Each paragraph states a finding, gives one or two numbers, and explains it; the tables
    hold the rest. Run-in headings name the comparison or the finding.
  - Abstract: "However, we find ..." for the turn. Introduction: the question is a question ("This raises a natural
    question: does ...?"), followed by "We find that it does not."
  - Contributions: three bullets of about 25 words. Captions: one bold lead and one or two sentences.
  - Ablation tables: `VGS (full)` first, then `w/o ...` rows with short labels, no qualifiers such as "same k" in the
    label (they go into the caption or the appendix). The benchmarks are abbreviated ME, ML, VM, CR; the abbreviations
    are defined once in Section 4 and in the caption of Figure 3.
- Cost figure (`fig_cost` in `scripts/p23_figures.py`): the legend sits above the panels and the axis title below them; with
  both at the bottom they overlapped.

## Phase 25 notes (one widened path for both readers; 2026-12-10, on the Windows machine)
- The Windows clone can run experiments now: `.venv` (Python 3.11; `.venv/Scripts/python.exe`), google-genai pinned to
  2.33.0 (3.x defaults to API v1, which answers "Developer instruction is not enabled" to every call with a system
  prompt). Run with `PYTHONUTF8=1` (the runners open files without an encoding; the default is GBK there) and with
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. The Gemini key is NOT in this clone: export
  `GEMINI_API_KEY` in the launching shell from the user's other project's `.env`; never copy or print it.
- Data present there: MemLens 32k (data/MemLens, with the official judge prompts), MemEye (data/MemEye), VisualMem
  (data.json, originals in data/visualmem_data, 1,024-px copies in data/visualmem_data_1024 made by
  `scripts/p25_vm_prep.py`). `results/memlens_dev.json` / `memlens_test.json` were rebuilt from the keys of
  `results/p16/hvis_memlens_dev.json` / `hvis_memlens.json`; `results/memeye_split.json` there is a placeholder (only
  `--split all` works). No CamRoll, no OpenRouter key: MemLens is judged with the official prompts on gemini-3.8-flash
  through `scripts/p25_run.py` (run_mm2 with that judge), so its MemLens numbers are NOT comparable with the paper's.
- One API process at a time: two processes appending to `cache/usage.jsonl` tore a line, and `gem.spend()` then ended a run
  at the end of a condition (its per-question file was already written). `p25_run.py` installs a tolerant `spend()`.
  run_mm2 prints its summaries only when the process ends (stdout is block-buffered when redirected): look at the
  per-question files, not at the log.
- Runs: `scripts/p25_dev.sh lite|strong|rest|test|test2` (MemLens dev 233 / test 466), tables with
  `scripts/p25_analyze.py [results/p25/dev|test]`, everything in `results/p25/summary.json`, narrative in RESEARCH_LOG P25.
- Findings (Gemini judge; dev / test / pooled 699): the selector reading 600-character index lines, with nothing else
  changed, is the shared core of both widened paths: lightweight 57.1 / 50.6 / 52.8 against standard 50.2 / 47.4 / 48.4
  and RAG@40 52.8 / 48.1 / 49.6; strong 72.1 / 69.5 / 70.4 against standard 64.4 / 62.0 / 62.8, RAG@40 68.2 / 72.3 / 71.0
  and the current union path 68.2 / 73.2 / 71.5 at 39% of its cost. On test alone it is 4.1 (lightweight) and 3.6
  (strong) below the reader's current path: the expectation stated before the test run failed. Notes help the lightweight
  reader (+2.4 pooled) and cost the strong reader about 3 points, also when the raw rounds are present, so no single path
  with notes works for both. With long lines as the only change the gate is close to a no-op above the threshold (the
  MemEye index is identical on 6 of 8 histories, CamRoll's on all): "always widen hurts MemEye" was an effect of the notes.
- Open, the user's decision: which widened path the paper uses, and whether the gate stays. The paper was not changed.

## Phase 26 notes (line length from visibility; 2026-12-10, on the Windows machine)
- User, after phase 25: "index length from visibility" is the story they like; long lines alone lose too much; the method
  should not look written for the datasets; the length rule may use a Gaussian or another distribution.
- Code: `mm2.VIS_RULE` / `VIS_SCOPE` / `line_budget()` / `round_visibility()`, `run_mm2 --vis_rule <rule> --vis_scope
  user|round`. Rules: `q:<tau>:<cap>` (shortest line showing a share tau), `g:<tau>:<sigma>:<cap>` (Gaussian soft gate),
  `b:<tau>:<m>:<cap>`, `lin:<cap>`. With `--compact ...shortid...` and `read+toc`, the reader gets the selector's index and
  every opened round names its index line (`mm2._context_parts`). Runs: `scripts/p26_runs.sh`, `p26_more.sh`,
  `p26_memeye.sh`; offline: `p26_where.py`, `p26_rule_stats.py`, `p26_analyze.py` (results/p26/summary.json).
- Facts to keep (Gemini judge, MemLens dev + test = 699): every rule that gives long messages more room yields the
  600-character index (soft gate g:0.8:0.1:600: 100% of the lines), so the rule's form is presentation only. The annotated
  evidence alone gives the lightweight reader 52.5 and the strong reader 70.7; long lines alone give 52.8 and 70.4. The
  strong reader with the index in its context: 71.7 at $10.1 per 1k (union path 71.5 at $18.2, RAG@40 71.0 at $14.9);
  the index hurts the lightweight reader (49.9). High image resolution does not help the strong reader (dev 73.0 vs 72.1).
  The notes prompt names MemLens question types; all has_answer turns of MemLens are user turns, so H(h) with the
  assistant reply in the denominator stays at 0.33 even when the whole user message is shown.
- Decided by the user on 2026-12-10 (see phase 27): the soft gate is the method. Paper numbers need the Qwen judge (Mac).

## Phase 27 notes (paper rewritten for the soft gate, numbers pending; 2026-12-10, on the Windows machine)
- User decision (2026-12-10): the method is the per-round Gaussian soft gate on the index line length. One index for the
  selector and both readers; the strong reader also reads the index on every benchmark; notes and the union path are out of
  the method; visibility counts the user message and the image descriptions (`--vis_scope user`). The user re-runs the
  experiments on the Mac. Until then the paper KEEPS THE OLD NUMBERS: do not replace a number with an estimate.
- State of the paper. New method: abstract, Sections 1-4 and 6-8, Figure 2 and its caption, the appendix paragraph on
  revised design choices. Previous configuration (old numbers, and old wording wherever it says widen / widened or
  standard path / notes / H(h) with the threshold 0.45): Section 5, every table, Figures 3 and 4, and the appendix sections
  Robustness Checks, Prompts, Additional Results, Ablation Protocol, Visibility Analyses, Cost and Deployment.
  `\draftnote{...}` prints this in the PDF at the start of Section 5 and of the appendix (hide with `\draftnotesfalse` in
  `main_polished.tex`; the sources carry `% PENDING RE-RUN` comments). Delete the notes when the numbers are in.
- Method text = code. Eq. 1: `mm2.round_visibility(r, caps, 200)`; Eq. 2-3: `mm2.line_budget` with
  `--vis_rule g:0.8:0.1:600 --vis_scope user --compact noassist,shortid,telegraph`. Not in the paper yet: the budget is
  rounded to ten characters, and a message that fits in 200 characters keeps its line (put both into the appendix).
  Lightweight reader `toc38:40|read:medium`; strong reader `toc38:40|read+toc:low` (with shortid the reader gets the
  selector's index and each opened round names its line; `--xcache` works, the index block is the cached prefix).
  The paper's earlier strong runs used `--compact noassist,telegraph` (full round ids): they are a different index
  rendering, so "one index for both readers" needs the shortid form for the strong reader on all four benchmarks.
- Re-run checklist (Mac, Qwen judge for MemLens). Phase 28 has since done item 3, the layout of item 2 and the offline
  part of item 5; what is left of them are the numbers named there. Unchanged by construction: RAG, hybrid, rerank, full context, the memory
  systems, lightweight VGS on CamRoll (its lines hold capture times only) and on the six MemEye histories without long
  messages (all but Card_Playlog_Test and Cartoon_Entertainment_Companion).
  1. Table 1, abstract, Section 5.1: VGS, both readers, MemLens-32k test, VisualMem, MemEye (two histories for the
     lightweight reader), and the strong reader on all four with the shortid index.
  2. Table 2 and Section 5.3: `VGS (full)` from 1; `w/o IVG` = every line at 200 characters (the lightweight "never
     widen" numbers 54.3 / 45.3 / 56.9 / 82.7 are this condition and stay valid); optional row with every line at 600
     (MemLens 48.3 is in the appendix; on MemLens the gate index equals it); `w/o global index` on the gated index.
  3. Section 5.4 and Figure 4 need a new design (fixed 200 / fixed 600 / IVG, and which lines the gate lengthens). The
     routing table (tab_gate), the swap table (tab_swap) and "Parts of the widened path" lose their subject: their
     numbers can move to one appendix paragraph on additions that VGS does not use (notes, the 40 most similar rounds).
  4. Figure 3 / Section 5.2, tab_select, tab_ablation_full, tab_std, tab_latency, tab_cost and the cost figure: VGS rows
     on MemLens and VisualMem (and the strong reader everywhere). tab_long: MemLens-64k and the enlarged MemEye histories.
  5. Appendix: visibility per benchmark under the new definition (`scripts/p26_rule_stats.py`, offline once the captions
     are cached), the share of lines the gate lengthens, the same index for other (tau, sigma), the three selection draws
     on MemLens. Optional: the lightweight reader with the index in its context (the index did not help it: MemEye
     .522 against .541 in phase 2 and .520 against .526 in the phase-16 exploration; MemLens here 49.9 against 52.8,
     Gemini judge). The method section no longer mentions this, see the terminology note below.
  The table scripts (`p16_compose.py`, `p17_final.py`) compose VGS from a standard and a widened run: with the soft
  gate VGS is ONE run per reader and benchmark, so they need a new source mapping before they are run again.
- Figures: one soft palette for all of them (`scripts/p23_figures.py` and `fig_overview.tex`): blue #5289C6 / #8BBAE1,
  orange #DC7B44 / #E7A77C, teal #007F68, purple #6A4FA9, gold #E3B662 (image descriptions, overview only). The four
  categorical colours pass the dataviz validator with `--pairs all` (worst pair CVD 9.3, normal 15.2), the light tints
  as ordinal pairs. Hatched orange on a light fill = what RAG misses or a summary loses; labels inside bars are ink.
  The user asked for softer colours for Figure 1 because it did not match the later figures; all five data figures were
  redrawn from the same summary files, with unchanged numbers.
- Overview figure (Figure 2, 16 x 9.3 cm): the top row keeps the pipeline; the index strips now have different lengths,
  with dashed guides at L0 and Lmax and an orange outline around the cells the gate added. Bottom row = the gate in
  three steps with its formulas: line visibility (cells shown / hidden by the base line), the Gaussian soft gate as a
  function plot (curve Phi((0.8 - v)/0.1), bell N(tau, sigma^2), dashed hard threshold, right axis = line length), and
  line length. The three example rounds are consistent across the panels (one cell = 50 characters; see the comment at
  the top of the file); keep them consistent when editing. Curve coordinates are literal lists: recompute them if tau,
  sigma or the plot box change. `figure_sources/overview/overview_reference.png` was re-exported.
- Terms in the paper (the user, 2026-12-10: "selector" and "reader" are not common in the memory field): the model that
  reads the index and returns the rounds is the **retrieval LLM** (code and logs: selector, `toc38`), the model that
  writes the answer is the **answer LLM** (code and logs: reader, `read`), "lightweight / strong answer LLM"; the step
  is "evidence retrieval", `S(q) = Ret(q, I(h))`, its output "the retrieved rounds". "Selector" and "reader" no longer
  appear in the paper (only in the labels `tab:selectors`, `sec:select`, `tab:select` and in file names). Because the
  step of VGS is now called retrieval too, the baseline is "similarity retrieval" or RAG: do not write bare
  "retrieval" where only the baseline is meant. "Set Reading" in the method's name, the paragraph "Reading" and
  "full-context reading" stay. The quoted prompts in the appendix are the real ones and were not edited (the
  retrieval prompt itself begins "You are the retrieval step ..."). Survey behind the choice: RESEARCH_LOG P27b.
- Formulas and references (2026-12-10, after the push of 16ee7f4). The main text now has six numbered equations:
  (1) S(q) = Ret(q, I(h)) and (2) y = Ans(q, {r : r in S(q)}) in the opening of Section 3; (3) visibility
  v(r) = |C0(r) cap C(r)| / |C(r)| with C(r) = content words of the user message and image descriptions and C0(r) those
  of the base line (the round content is no longer written r-bar; the figure uses the same symbols); (4) the random
  budget L~(r) = Lmax if v(r) + eps < tau else L0; (5) g(r) = Pr[v(r) + eps < tau] = Phi((tau - v(r)) / sigma);
  (6) L(r) = E[L~(r)] = L0 + g(r)(Lmax - L0). Eq. 3 is cited as a set-based ROUGE-1 recall (Lin, 2004) and the
  expectation of a stochastic Gaussian gate as in GELU (Hendrycks and Gimpel, 2016; checked in the paper's text).
  Section 2 gives the RAG score cos(e(q), e(r)) inline. The code is unchanged and still matches.
- References: 72 (36 before). 23 new entries were checked against arXiv, ACL Anthology or Crossref pages before they
  went into refs.bib; 13 entries that were already in refs.bib are cited again, with the descriptions of the first
  draft (`git show main:paper/sections/06_related.tex`). Not verified: volume and pages of the BM25 monograph (left
  out of the entry) and the venues of Self-RAG, VisRAG and RankZephyr (entered as arXiv preprints). The main-text
  Related Work keeps the closest work; Appendix L "Additional Related Work" holds the rest. `wang2023selfconsistency`
  stays uncited (the method no longer samples).
- Cost wording: state the unit once ("US dollars per 1,000 questions"), then plain numbers or ratios; no dollar signs
  in running text (the user found them ugly).
- Page budget: the Conclusion ends at ruler line 598 and page 8 ends at 604, so six lines are free; the draft note at
  the start of Section 5 takes another six that return when it is deleted. Build until the .aux is stable (four
  pdflatex passes after a change of the bibliography): with fewer passes the review line numbers of acl.sty land on
  top of the text.
- Scope of the re-run, as told to the user: most items are replacements of numbers in the existing layout (Table 1,
  Figure 3, cost, latency, standard metrics, longer histories, selection draws). Not replacements: the two IVG rows
  of Table 2, Section 5.4 with Figure 4, and the appendix items that describe the widened paths (routing table,
  swap table, parts of the widened path, the two widened-path prompt paragraphs). New for the soft gate: sensitivity
  to tau and sigma, and the comparison with every line at 600 characters. Both can start from offline index
  statistics (`scripts/p26_rule_stats.py`). Known from P26: on these benchmarks the gated index is almost the
  600-character index, so that row will tie with IVG; the paper must not claim an advantage over it.
- Removed at the user's request (2026-12-10): the sentence that explained why the lightweight answer LLM does not
  receive the index. The method keeps the original statement only ("The strong answer LLM also receives the index").
  Do not write "one index for the retrieval LLM and both answer LLMs": the lightweight answer LLM does not read the
  index, so the phrase is easy to misread. Say that the gate setting is the same for every benchmark.

## Phase 28 notes (the gate in the index: Section 5.4, Figure 4, gate settings; 2026-12-11, on the Windows machine)
- User (2026-12-11): push the state of phase 27 (done, `bee2b47`), then see whether the two groups that are not
  replacements of numbers can be done on the Windows machine: (a) content that described the two reading paths,
  (b) sensitivity to tau and sigma and the comparison with every line at 600 characters. Both are done WITHOUT accuracy
  runs. Spend: $2.34 for the image descriptions of MemEye and VisualMem (2,063 calls; total on this machine $68.88).
- BUG FIXED in `src/mm2.py` (`line_budget`): the budget cache was keyed by round id and message length, and the
  VisualMem personas share event ids, so 22 of 10,166 VisualMem lines took the budget of another persona's round when
  all personas ran in one process. The key is now the round's content. MemLens and MemEye never collided with a
  different value (checked: 0 differing budgets), so the phase-26 results stand. Pull this before any VisualMem run
  with `--vis_rule`.
- `scripts/p28_gate_stats.py [memeye memlens visualmem camroll] [--offline] [--tex]`: index statistics only (line
  visibility at L0, which lines the gate lengthens, visibility and index size with base lines / the gate / every line
  at L_max, the grid over tau and sigma, other L_max, what stays hidden on lines that hold their whole message).
  Budgets are computed in closed form and asserted equal to `mm2.line_budget` under two rules. Output
  `results/p28/gate_stats.json` (ignored by git: add it with `git add -f`); `--tex` writes `tab_gate.tex`.
  `scripts/p23_figures.py gate` draws Figure 4 from that file; a benchmark without per-line statistics (CamRoll here)
  enters panel (b) from `results/p16/hvis_camroll.json`, where H200 = H600 shows that no line changes.
  The first run on a machine writes the image descriptions (about $0.001 each). On the Mac: run it once with CamRoll
  and the Mac's descriptions (`python scripts/p28_gate_stats.py --tex`, then `python scripts/p23_figures.py gate`)
  and update the numbers of Section 5.4 and Appendix F if they move; MemLens there needs `results/memlens_test.json`
  or the tracked `results/p16/hvis_memlens.json` (the script falls back to its keys).
- Facts (descriptions generated on the Windows machine; MemEye 8 histories / 848 lines, MemLens-32k test 466 / 30,207,
  VisualMem 10 / 10,166): the base line cuts the message of 3.5% / 57.7% / 16.9% of the rounds and the gate lengthens
  every one of them (mean budget 332 / 549 / 402); their visibility goes 0.86 -> 0.92, 0.60 -> 0.90, 0.79 -> 0.92;
  H(h) averaged over histories 0.904 -> 0.909, 0.735 -> 0.909, 0.885 -> 0.906 (CamRoll 0.99, unchanged); index
  characters +1.8% / +38.5% / +3.0%. Lines identical to the paper's setting: tau 0.7: 97.1 / 97.4 / 97.2%; tau 0.9:
  98.2 / 99.99 / 99.98%; sigma 0.05: 97.8 / 98.9 / 98.0%; sigma 0.2: 98.1 / 99.8 / 99.98%; tau 0.6: 96.5 / 81.2 /
  87.3%; hard threshold: 97.3 / 94.6 / 90.9%. The statement "at least 97%" holds when ONE parameter moves; at
  tau 0.7 with sigma 0.05 it is 91% (MemLens) and 89% (VisualMem), so do not write it as a joint range.
  Every line at 600 characters: the index differs from the gated one on 15 MemEye lines (all in Card_Playlog_Test, a
  card-game log whose turns repeat the same words, so v is high although the message is long), 3 MemLens and 2
  VisualMem lines. On lines that hold their whole message about 9-10% of the content words stay hidden: function
  words dropped by the compression (30% / 82% / 74% of them) and words of descriptions beyond 220 characters
  (68% / 4% / 15%); 24-42% of the descriptions are longer than 220 characters.
- Paper after this phase. Table 2 and tab_ablation_full have ONE row `w/o IVG` (the earlier "never widen" numbers,
  54.3 / 45.3 / 56.9 / 82.7: every line at 200 characters, still valid); the "always widen" row is gone.
  Section 5.3 says what `w/o IVG` is. Section 5.4 is "Which Lines IVG Lengthens" with the new Figure 4 (index
  statistics, no accuracy) and one sentence on the tie with a single length of L_max. Appendix: "Routing per
  question", "Routing policies" and the prompt paragraphs of the two widened paths are removed; Appendix F has
  "Line visibility", "Gate settings and fixed lengths" (tab_gate.tex, written by the script; "we claim no
  difference" from fixed 600), "Additions that VGS does not use" (tab_swap.tex: nothing / notes / top-40 rounds for
  both answer LLMs, measurements of the earlier method from `results/p16/swap.json`, kept on purpose) and "Shorter
  index lines" (visibility 0.92 -> 0.80 / 0.67 at 60 / 30 characters). No "standard path" or "widened path" is left
  outside the draft note and the paragraph on revised design choices. Main text ends at ruler line 599 of 605 on
  page 8; 20 pages.
- Still waiting for the re-run (unchanged list): every VGS accuracy, cost and latency; in Table 2 the rows
  `VGS (full)` and `w/o global index`; the accuracy clauses of Sections 5.3 and 5.4 are qualitative and were written
  to survive it (MemLens falls without IVG, the others change little). The 4.2 rounds per question and FSR 27.0 of
  MemLens with lengthened lines are the Mac's numbers for the selection on 600-character lines.
- What the Windows machine could still run if the user asks (not run, cost stated to the user): VisualMem and MemEye
  with base lines and with the gate, both answer LLMs, about $25 (their scoring is the paper's: exact letter, MemEye
  judge on gemini-3.8-flash); MemLens only with the Gemini judge, or its predictions judged on the Mac.

### Phase 28b (2026-12-11): the paper reports the robustness of the gate only

Decision of the user: the paper does not compare IVG with one fixed length of L_max for every line. Section 5.4 and
Appendix F report the sensitivity to tau and sigma and the hard threshold; Table `tab_gate.tex` ends with the base-length
row. `results/p28/gate_stats.json` still holds the fixed-length statistics (`fixed_lmax`, `gate_equals_fixed_lmax`, and
`fixed` for 300 / 400 / 500 characters) for internal use. Do not add the fixed-L_max comparison back without asking.
Still in the appendix: "a fixed length of 2,000 characters gives 48.5, against 48.3 for 600" (justifies L_max) and the
48.3 in the notes paragraph; both are old measurements of fixed 600-character lines on MemLens.

### Phase 28c (2026-12-11): placeholder table and the checklist in the paper

- `paper_acl/sections_polished/tab_length.tex` (Table 3, Section 5.4, hand-written): MemLens only. Top: base lines, 300,
  400, hard threshold, IVG with final index statistics and an empty accuracy column (45.3 for base lines is measured).
  Bottom: accuracy by thirds of the histories by H(h), empty. Only this table was added to the main text on purpose.
- `tab_gate.tex` has rows for 300 and 400 characters (script: `fixed` in `gate_stats.json`).
- The appendix ends with "Checklist for the Re-run (draft only)", inside `\ifdraftnotes`: runs, tables and figures that
  take new numbers, and what is unchanged. It replaces the phase-27 list above as the current one.
- Pages: with draft notes the main text ends on page 9 (ruler 600); with `\draftnotesfalse` it ends at the bottom of
  page 8, so the paragraph that will read Table 3 needs about its own length cut elsewhere.

### Phase 28d (2026-12-11): Figure 4 redrawn (not pushed when written)

The user found that the first phase-28 Figure 4 (per-benchmark histograms and history visibility 0.90 -> 0.91 on three
benchmarks) made the method look small. Now: (a) MemLens lines by visibility with base lines and with IVG (whole
message on 42% -> 99% of the lines; 55% -> 4% below tau); (b) mean visibility of the lines IVG lengthens, before and
after (ML 0.60 -> 0.90, VM 0.79 -> 0.92, ME 0.86 -> 0.92), tick labels = share of lines lengthened, y-axis from 0.5.
History-level means dilute the effect with the lines that needed nothing: keep them in the appendix text only.
`gate_stats.json` gained `hist_gate`. Candidate replacement once the re-run exists: accuracy by thirds of H(h).

### Phase 28e (2026-12-11): figure guide and expected ranges for the re-run

- `paper_acl/figure_sources/overview/OVERVIEW_FIGURE_GUIDE.md` (Chinese; copy in `E:\sqx\_skills\overview-figure-guide.md`
  on the Windows machine): how the overview figure is drawn, which papers it follows, the user's preferences.
- The re-run goes to students. Pending cells of Table 3 carry grey expected ranges (`\pred{...}` in `main_polished.tex`),
  and the draft checklist at the end of the appendix has a table of expected ranges for the VGS runs, their basis, and
  six checks for a result outside its range. The ranges are predictions from earlier measurements, not results: replace
  each `\pred` cell with the measured number and delete the checklist before submission.

## Phase 29 notes (new VGS numbers, Figure 1 redrawn, the contact-sheet story; 2026-12-13, Windows machine; NOT pushed when written)
- Numbers given by the user on 2026-12-13 (no per-question files on this machine): VGS light / strong = MemEye 54.3 / 79.5,
  MemLens 51.3 / 72.5, VisualMem 57.9 / 92.1, CamRoll 82.7 / 91.5; full context on CamRoll 73.8 / 90.7 at 24.46 / 188.23
  US dollars per 1,000 questions. Three strong cells changed (79.3 -> 79.5, 69.3 -> 72.5, 89.9 -> 91.5); the four
  lightweight cells equal the earlier ones (asked the user whether they were re-run). Entered in tab_main, tab_retrieval,
  the first rows of tab_long, tab_cost (CamRoll full context), `results/p16/main_cells.json` (rounded values with a
  `note` field; VGS costs are still the earlier ones) and the cost figure. VGS is now best with the strong answer LLM
  on MemLens and CamRoll and ahead of hybrid / rerank everywhere (0.5 to 6.0 points), so Section 5.1, the Conclusion,
  the Limitations and two sentences of Appendix A no longer say "only when histories are long".
- Table 3: IVG accuracy 51.3 is measured; the grey ranges of the other rows were re-derived from 45.3 and 51.3. My
  earlier range for this cell (46.5-50.5) was too low: the checklist says so. The draft checklist is now "Checklist for
  the Remaining Runs" (done / still needed / numbers still from the previous configuration).
- Figure 1 redrawn after a survey of 15 first figures (HippoRAG 2, Self-Route, LOFT as models): (a) one mark pair per
  benchmark (dot = RAG, short line = full context, orange bar = gap with its number), (b) solid bars, grey for text and
  orange for multimodal, (c) bars with a dashed reference at the original images and an arrow for the loss. No
  hatching, no bands, no axis break; bold claim titles. Rules in section 7 of
  `paper_acl/figure_sources/overview/OVERVIEW_FIGURE_GUIDE.md`. Colours `BLUE_D` / `VERM_D` were added for label text.
- Inspiration story (the user wanted one in the introduction, like the valley echo of their AI-review paper, and had
  rejected an earlier "zipper" idea): the photographer's contact sheet. One paragraph before the method paragraph;
  GMI "is the contact sheet of a history", IVG "is the loupe". Alternatives offered to the user: hippocampal indexing
  theory (already used by HippoRAG), a library card catalogue. Their reaction is not known yet.
- Page budget: to make room, Related Work lost four sentences (two moved to Appendix L). With `\draftnotesfalse` the
  main text ends at the bottom of page 8; with the draft notes it runs nine lines onto page 9.
- 2026-12-13, after the user read phase 29: the contact-sheet story is accepted. They prefer cuts in the Conclusion over
  cuts in the Introduction: the two gate sentences removed from the introduction are back, and the Conclusion is four
  sentences. Related Work keeps its phase-29 cuts. With `\draftnotesfalse` the Conclusion ends three lines above the
  bottom of page 8.

### Phase 29b (2026-12-13): new ablation rows (NOT pushed when written)

- Measured by the user's side, lightweight answer LLM, ME / ML / VM / CR: `w/o IVG` 53.0 / 46.8 / 56.9 / 79.4 (earlier
  54.3 / 45.3 / 56.9 / 82.7), `w/o global index` with gated lengths 49.8 / 50.6 / 52.2 / 81.6. Entered in tab_ablation,
  tab_ablation_full (accuracy only; its full-set recall is old) and Table 3 (base lines 46.8, grey ranges re-derived).
- OPEN: on CamRoll the gate changes no line, so VGS (82.7) and `w/o IVG` (79.4) read the same index; the 3.3 points are
  two runs of one configuration or a problem in the run. The text does not claim an IVG gain on CamRoll; a draft note
  and the checklist ask for a check and repeated runs.
- Text: Section 5.3 says accuracy without IVG falls most on MemLens (4.5 points); Table 3 covers MemLens "where base
  lines cut the most messages and where removing IVG costs the most". No sentence says the other benchmarks are unchanged.
- Later on 2026-12-13: the CamRoll 79.4 was a run with network failures; the repeated run equals VGS (82.7), entered in
  both ablation tables. Table 3 is measured (user's numbers): 300 / 400 characters / hard threshold = 48.5 / 50.0 / 50.4;
  thirds by H(h), low / mid / high: IVG 43.6 / 49.7 / 60.6, w/o IVG 35.3 / 45.8 / 59.4. Section 5.4 has the paragraph
  "Accuracy follows visibility". No `\pred` cell is left. To fit page 8 (now full to the last line without draft notes):
  four clauses cut in 5.3 / 5.4, one sentence shortened in Related Work and in the Conclusion. Pending: strong-answer-LLM
  ablation (running on the user's side); MemEye `w/o IVG` 53.0 against 54.3 was not re-checked.
- Review build (2026-12-13, user's request, for a pass through an automatic reviewer): `main_polished.tex` now has
  `\draftnotesfalse` (blue draft notes and the checklist hidden) and a new flag `\extlimitsfalse` that hides Appendix A
  "Extended Limitations and Robustness Checks" with tab_selectors and the three pointers to it (Section 5.3, Limitations,
  Ablation Protocol). Nothing was deleted: set both flags to true to restore. 19 pages, main text ends on page 8.

## Phase 30 notes (after the first pass through an automatic reviewer; 2026-12-13; NOT pushed when written)
- User decisions: the upper block of Table 3 (fixed 300 / 400 characters, hard threshold; measured 48.5 / 50.0 / 50.4
  against 51.3 for IVG) is OUT of the paper, because a reviewer read the 0.9 points over the best simpler choice as a weak
  case for the soft gate. Do not add accuracies of fixed lengths back. The split by thirds of H(h) is now an appendix
  table (`tab_length.tex`, Visibility Analyses) with one sentence in Section 5.4. `tab_ablation_full.tex` is no longer
  input (two reviews asked to drop it). Appendix prose follows the main-text rule: one finding, one or two numbers.
- Stale text fixed: CamRoll details said full context "was not run"; Retrieval baselines still had VGS 69.3 on MemLens
  and "seven of eight" against the reranker (now all eight); Recall@10 is defined as the per-question mean
  (`scripts/p13_metrics.py`), while tab_ranks pools evidence rounds.
- Removed from the PDF: "Additions that VGS does not use" with `tab_swap.tex` (earlier-method numbers 45.3 / 58.4 that
  contradict the current tables); absolute numbers of fixed 600-character lines (48.3) and of the old strong VGS (79.3).
- Cost: the caption of tab_cost now says "including caches and the construction of each memory system", and the Cost
  model paragraph says image descriptions and embeddings are shared by all methods and left out (15.6 dollars for
  CamRoll). INFERRED from arithmetic (RAG@40 on CamRoll costs 1.3 per 1,000 questions, the descriptions alone 15.6);
  not checked against the ledgers on the Mac. The user was asked to confirm.
- Known and stated in the Ablation Protocol: on MemLens the top-100 index is the whole index, so `w/o global index`
  (50.6) repeats VGS (51.3) and the bottom-block row `retrieval LLM` (45.3, old run) repeats `w/o IVG` (46.8).
- Page budget: without Table 3 the main text ends on page 8 with about 13 lines free; the sentences cut on 2026-12-13
  (CamRoll clause in 5.3 / 5.4, Conclusion, Related Work) are restored. 18 pages in the review build.

## Phase 31 notes (the method is renamed ContactSheet; where the gains come from; 2026-12-16; NOT committed when written)
- Trigger: an automatic reviewer said the name "Visibility-Gated Set Reading" points at the two parts with the weakest
  evidence (IVG gains on MemLens only; the row `w/o set output (ranking)` loses nothing). The user's decision: change the
  name to one that echoes the introduction's story, so that it cannot collide with the module names in the ablation.
  The method is now **ContactSheet** (the exact form is my choice; macro `\vgs` in `main_polished.tex`, defined as
  `Contact\-Sheet` so that TeX may split it at that point only). GMI and IVG keep their names. "VGS" and "Set Reading"
  no longer appear in the PDF; file names (`vgs_access.pdf`), labels, the macro name and the code keep `vgs`.
  Title, the two limitations and the contact-sheet story are unchanged.
- Where the gain comes from, lightweight answer LLM (`results/p16/paper_stats.json`, key `story`; ME / ML / VM / CR):
  GMI with base lines over RAG@40 +3.7 / -0.2 / +11.9 / +10.3, IVG on top +1.3 / +4.5 / +1.0 / 0. Gain on the questions
  where RAG@40 misses evidence +6.2 / +6.7 / +22.1 / +16.8, on those where it holds all of it +4.9 / +3.0 / +1.9 / +9.2;
  share of the total gain from the missed-evidence questions 11% / about 55% (old MemLens configuration) / 93% / about
  20%. So "evidence access" explains VisualMem; on MemEye and CamRoll most of the gain comes from questions whose
  evidence RAG@40 already retrieves, where the retrieval LLM returns about seven rounds instead of forty; on MemLens the
  whole gain is IVG (46.8 without it, RAG@40 47.0). Do not write "nine tenths of the gain" without naming VisualMem.
- Paper: contributions = finding, method (both modules in one bullet), experiments. Section 5.2 is "Where the Gains
  Come From" with two run-in paragraphs (evidence that similarity ranks low; the same evidence in fewer rounds);
  Section 5.3 starts with "The two modules matter on different benchmarks"; Section 2 has one sentence on larger
  budgets (CamRoll, lightweight answer LLM: 75.4 with 10 rounds, 72.4 with 40). Figure 3(b) labels both bars and its
  axis labels no longer name the method; the cost figure's legend says "ContactSheet (ours)"; the overview figure's last
  column is titled "Reading" and `figure_sources/overview/overview_reference.png` was re-exported (cropped from the
  built PDF, page 3, at 420 dpi). Table rows say `ContactSheet` without "(ours)" (the name with "(ours)" does not fit
  the first column of the cost table); `tab_long` heads its columns "Ours".
- Page budget: the name is nine characters longer and occurs about thirty times in the main text. To keep the
  Introduction on page 2 (Figure 2 then stays at the top of page 3; the user dislikes an introduction that runs onto the
  next page) the abstract does not explain the name and the bullets are short. To end the main text on page 8: the
  cosine prefilter moved from Section 3.1 to the appendix paragraph "Index size", the caching paragraph lost one
  clause, Section 5.5 no longer repeats the cost ratio to full context, and the Conclusion names no module. State
  after this phase (review build: draft notes and Appendix A hidden): 19 pages, the Conclusion ends on page 8 with
  about four lines free, 0 overfull boxes, no split name.
- After any edit of Sections 1-7, check that the name is not split across lines (search the PDF text for
  "Contact-" at a line end) and reword the sentence if it is.
