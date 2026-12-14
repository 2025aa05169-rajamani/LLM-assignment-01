# Parallel Work Contract (4 members, one notebook)

## Why a contract is needed
A single `.ipynb` is one JSON file holding outputs, execution counts and every cell. Four people editing it at once
produces merge conflicts on almost every pull. In addition, the current notebook passes data between cells through
**in-memory variables** (`tokenizer`, `generate_text`, `base_eval_model`, `eval_subset`, ...), so one member's change
can silently break another's cells.

**Solution:** each member edits only their own section file in `sections/`. Sections exchange data **only through
files on disk** and **only through `common/`**. The notebook is a generated artifact (`build`), not an edit target.

## Workflow
```powershell
python tools/nbsections.py split llm-assignment01.ipynb   # one-time (already done); notebook -> sections/*.py
# ... each member edits ONLY their section file (open it in VS Code: "# %%" cells run interactively) ...
python tools/nbsections.py build llm-assignment01.ipynb   # assemble the final single notebook
```
- Never hand-edit the generated notebook; re-run `build`. Edits made there are overwritten.
- Recommended: `git init`, commit `sections/`, `common/`, `tools/`, docs. Add the notebook only at release.
- One branch per member (`m1-data`, `m2-tokenize`, `m3-cpt-eval`, `m4-qlora-infer`). Merge to `main` via PR; reviewer = next member.

## Ownership
| Section file | Owner | Scope |
|---|---|---|
| `sections/s00_setup.py` | **Frozen** (changes need all 4 to agree) | Title, imports, dirs, config |
| `sections/s01_data_cleaning.py` | Member 1 | A1 extraction, cleaning, stats |
| `sections/s02_tokenize_model.py` | Member 2 | A2 tokenize/pack, A3 model audit, baseline |
| `sections/s03_cpt_eval.py` | Member 3 | A4 CPT training, A5 perplexity, forgetting |
| `sections/s04_qlora_inference.py` | Member 4 | Part B1-B3 and Part C |
| `sections/s05_wrapup.py` | Member 4 (all review) | Metrics summary, checklist, conclusions |
| `common/config.py`, `common/helpers.py`, `common/contract_checks.py` | **Frozen** | Shared; changes via PR, all 4 approve |

If you need a change in another member's section or in `common/`, open a PR or message the owner. Do not edit directly.

## Data handoffs (the only allowed interfaces)
| # | Producer -> Consumer | Artifact | Schema / rule | Validator |
|---|---|---|---|---|
| 1 | M1 -> M2, M4 | `data/processed_txt/*.txt` | UTF-8, English, >= `min_chars`, deduplicated, non-empty | `check_clean_corpus()` |
| 2 | M1 -> all | `reports/cleaning_stats.csv` | cols `step, doc_count, removed_since_prev` | n/a |
| 3 | M2 -> M3 | `data/packed/packed_sequences.parquet` | single column `input_ids`, each row exactly `max_seq_len` ints, BOS/EOS-wrapped docs | `check_packed_dataset()` |
| 4 | M3 -> M4 | `artifacts/cpt_model_final/` | HF checkpoint **plus** tokenizer files | `check_cpt_checkpoint()` |
| 5 | M4 (B1 -> B2) | `data/instruction/instructions_{train,eval}.jsonl` | one JSON per line, keys `instruction`, `response`; 80/20 | `check_instruction_data()` |
| 6 | M4 (B2 -> B3/C) | `artifacts/adapters/balanced_adapter_final/` | PEFT adapter | `check_adapter()` |

Rules:
1. **Producer** calls its validator as the last cell of its section; **consumer** calls the upstream validator as its first cell.
2. A section must run from a fresh kernel given only the upstream artifacts on disk (no variables from other sections).
3. Report files go to `reports/<name>.csv` (name stable; downstream/analysis cells may read them).
4. Changing a schema = contract change: update this file, the validator, and notify consumers in the same PR.

## Shared names (import from `common`, do not redefine)
```python
from common.config import CONFIG, SEED, DOMAIN_PROMPTS, GENERAL_PROMPTS, PACKED_PARQUET, CPT_MODEL_DIR, ADAPTER_DIR, ensure_dirs
from common.helpers import load_tokenizer, load_base_model, load_cpt_model, generate_text, compute_perplexity, heldout_split_indices
from common import contract_checks as cc
```
- **One tokenizer:** always `load_tokenizer()` (base model). Never train or swap tokenizers.
- **Fixed prompts:** `DOMAIN_PROMPTS` / `GENERAL_PROMPTS` are identical everywhere (Part A baseline, B3, Part C).
- **Held-out set:** CPT training (M3) and perplexity (M3) must both use `heldout_split_indices(n, ratio, SEED)`. Never use `random_split`.
- **Seeds:** `SEED = 42` everywhere.

## Cross-section variable dependencies to remove (found in the current notebook)
| Cell uses | Defined in | Replace with |
|---|---|---|
| `tokenizer` (s03, s04) | s02 | `load_tokenizer()` |
| `generate_text`, `domain_prompts` (s03, s04) | s02 | `generate_text`, `DOMAIN_PROMPTS` from `common` |
| `base_model` as Trainer model (s03) | s02 | `load_base_model()` inside s03 |
| `base_eval_model`, `cpt_eval_model` (s04) | s03 | `load_base_model()`, `load_cpt_model()` inside s04 |
| `random_split(...)` for eval set (s03) | s03 | `heldout_split_indices(...)` |
| `CONFIG`, `SEED`, dir constants (all) | s00 | `from common.config import ...` |

Each owner does this refactor in their own file. Until done, running sections out of order will fail with `NameError`.

## Synthetic starter data (so nobody waits for upstream)
`python tools/make_synthetic_data.py [--tiny-model]` creates a minimal artifact for **every** handoff above:

| Handoff | Synthetic file | Who can start immediately |
|---|---|---|
| raw input | `data/raw_pdfs/synthetic_*.pdf` (8 PDFs: 5 clean + 1 exact duplicate + 1 too-short + 1 French) | M1 (every cleaning filter removes exactly 1 doc: 8 -> 7 -> 6 -> 5) |
| #1 clean corpus | `data/processed_txt/synthetic_*.txt` (5 docs) | M2, M4 |
| #3 packed dataset | `data/packed/packed_sequences.parquet` (40 x 512, real Qwen tokenizer ids) | M3 |
| #4 CPT checkpoint | `artifacts/cpt_model_final/` (**tiny random** Qwen2, real tokenizer; local only, regenerate with `--tiny-model`) | M4 (plumbing only) |
| #5 instructions | `data/instruction/instructions_{train,eval}.jsonl` (16 / 4) | M4 B2/B3 |
| report | `reports/synthetic_cleaning_stats.csv`, `reports/synthetic_token_stats.csv` | all |

Rules:
- Synthetic data is for **pipeline plumbing only**: tiny, repeated text and a random model give meaningless loss/perplexity. **Never report results from it.**
- When real upstream output exists, the producer overwrites the fixed-name file (packed parquet, instruction JSONL); consumers then re-run.
- `synthetic_*` raw/txt files are committed; real PDFs and `artifacts/` are not (see `.gitignore`). Delete the `synthetic_*` files before the final real run so they do not pollute the corpus.

## Member 4 smoke test (no GPU, no network)
```powershell
$env:LLM_SMOKE='1'; $env:PYTHONIOENCODING='utf-8'
python tools/make_synthetic_data.py --tiny-model     # once
python sections/s04_qlora_inference.py               # whole Part B + C on the tiny model, a few minutes on CPU
```
Writes only to `reports/smoke/`, `artifacts/adapters_smoke/`, `data/instruction/smoke_*.jsonl`. It verifies wiring (SFT with chat template,
adapter switching, speculative decoding, cost maths), not quality. 4-bit rows are marked `SMOKE stand-in: NOT 4-bit` because
bitsandbytes needs CUDA. Real runs: unset `LLM_SMOKE` on the RTX 6000 server.

## Environment
- Install: `pip install -r requirements.txt` (pinned versions identical for all 4 members).
- Do not commit: raw PDFs, `artifacts/`, model weights, caches (see `.gitignore`).
- Model sizes: dev/smoke test on `Qwen/Qwen2.5-0.5B-Instruct` (set via `CONFIG['base_model_name']`) before full runs.

## Definition of Done per section
- Runs top-to-bottom from a fresh kernel; produces its artifacts/reports; validator passes.
- Brief written analysis cell (markdown) with required justification.
- Final integration: one member runs `build` and executes the whole notebook cleanly before submission.

## Integration checkpoints
1. Day 2: M1 publishes `processed_txt` (even a small sample) so M2 can proceed.
2. Day 3: M2 publishes `packed_sequences.parquet`; M3 starts CPT pilot.
3. Day 5: M3 publishes `cpt_model_final`; M4 starts B1 (can develop earlier with the base model, then swap).
4. Day 9: M4 publishes adapter; M3 supports C1 tables/analysis; all review.
5. Day 10: build, clean full rerun, submit.
