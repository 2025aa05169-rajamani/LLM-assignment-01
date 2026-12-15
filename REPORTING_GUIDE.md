# Reporting Guide — building the results report from `reports/`

This guide explains how to turn the files in `reports/` into the written results report (tables, charts and the short analysis)
for `llm-assignment01.ipynb`. Every number in the report should come from a file in `reports/`, never from memory or from a smoke run.

---

## 1. Ground rules

1. **Prompts live in one place.** The 10 domain prompts (`DOMAIN_PROMPTS`) and the 10 general prompts (`GENERAL_PROMPTS`, with their accepted
   answers in `GENERAL_EXPECTED`) are defined only in notebook cell **1a**. Do not copy them elsewhere. If you change a prompt, re-run the notebook
   from cell 1a, because `baseline_domain_outputs.csv`, `catastrophic_forgetting_check.csv` and
   `domain_prompt_comparison_all_models.csv` all depend on them.
2. **One consistent run.** All files you quote must come from the same run: same base model, same `max_seq_len`, same corpus.
3. **No smoke or synthetic numbers.** Anything under `reports/smoke/` or any file prefixed `synthetic_` is wiring-test output. Do not quote it.
4. **Quote the file name** next to each table or number (the assembly script below does this automatically).

---

## 2. Which file feeds which part of the report

| Report section | File in `reports/` | Produced by notebook step | What to take from it |
|---|---|---|---|
| A1 Data cleaning | `cleaning_stats.csv` | Step 3 and 4 (cleaning) | docs after each filter; the step with the largest `removed_since_prev` |
| A1 (detail) | `extraction_report.csv`, `cleaning_report.csv`, `document_quality_report.csv`, `pii_redaction_report.csv`, `pii_residual_report.csv`, `near_duplicate_pairs.csv`, `quality_summary.json` | extended cleaning pipeline | per-document pages, flags, PII redactions, near-duplicates |
| A2 Tokenisation | `token_stats.csv`, `token_lengths.csv`, `packing_summary.json`, `packed_quality_report.json` | Step 5 and 6 | total tokens, avg tokens per doc, packed sequences, dropped remainder |
| A3 Architecture | `architecture_audit.csv` | Step 7 | parameters, layers, heads, hidden size, `lm_head_matches_vocab` |
| A3 Baseline | `baseline_domain_outputs.csv` | Step 8 (10 domain prompts) | base-model answers before CPT |
| A4 CPT training | `cpt_loss_logs.csv`, `cpt_eval_loss_logs.csv`, `cpt_loss_curve.png`, `cpt_train_summary.csv` | Step 10 and 11 | first/last loss, plateau step, runtime, peak VRAM |
| A5A Perplexity | `perplexity_comparison.csv` | Step 12 | `base_model_ppl`, `cpt_model_ppl`, `ppl_reduction_percent` |
| A5B Forgetting | `catastrophic_forgetting_check.csv` | Step 13 (10 general prompts) | counts of `Retained` / `Forgotten` / `Unclear` |
| B1 Instruction data | `instruction_split_stats.csv`, `instruction_grounding.csv`, `b1_prompt_template.txt` | B1-a to B1-c | pairs per task and split, grounding score, exact prompt template |
| B2 QLoRA | `qlora_training_summary.csv`, `qlora_<name>_log.csv` | B2-b | trainable params, train seconds, final loss, peak VRAM |
| B3 Comparison | `domain_prompt_comparison_all_models.csv` | B3-a (10 domain prompts) | base vs CPT vs QLoRA text, word count, distinct-2 |
| B3 Held-out eval | `b3_eval_rouge_sentiment.csv` | B3-b | ROUGE-L per task, sentiment accuracy, CPT vs CPT+QLoRA |
| B3 Routing | `routing_accuracy.csv`, `adapter_routing_demo.csv` | B3-c | routing accuracy, which adapter handled each query |
| Charts | `summary_charts.png`, `quality_metrics/*.png` | results charts cell | figures for the report |

---

## 3. Step-by-step

### Step 1 — Check what is already published
```powershell
Get-ChildItem reports -Recurse -File | Sort-Object FullName | Select-Object FullName, Length, LastWriteTime
```
Compare the list with the table above. Missing files mean the matching notebook step has not been run yet (see Step 2).

### Step 2 — Fill the gaps by running the notebook
Run from a fresh kernel, top to bottom: cells 1, **1a**, 1b, then Part A, then Part B. The files for A4, A5, B1, B2 and B3 are only written by those steps.
After the run, `reports/` must contain every file in the table above. The "Consolidated results" cell prints which ones are still missing.

### Step 3 — Check the files are consistent
Before writing anything, confirm that the files come from one run:

| Check | Where | Should be |
|---|---|---|
| Same base model | `architecture_audit.csv` -> `model_name` | the model you trained |
| Same sequence length | `token_stats.csv` -> `max_seq_len` (and `packing_summary.json` -> `sequence_length`) | equal values |
| Packed sequences match | `token_stats.csv` -> `num_packed_sequences` vs the CPT log | same dataset |
| Prompt counts | `baseline_domain_outputs.csv`, `domain_prompt_comparison_all_models.csv` | 10 rows each |
| Prompt counts | `catastrophic_forgetting_check.csv` | 10 rows |
| No smoke data | `reports/` top level | no `smoke` or `synthetic_` files |

> **Known mismatch in the files published so far:** `token_stats.csv` (512-token sequences, Qwen2.5-0.5B-Instruct) and
> `packing_summary.json` (1024-token sequences, Qwen2.5-1.5B) come from different runs, and `cleaning_report.csv` (2 documents) differs from
> `cleaning_stats.csv` (13 documents). Use one set only and regenerate the other, otherwise the report will contradict itself.
> Also `baseline_domain_outputs.csv` was written before the prompt set grew to 10; re-run Step 8 to refresh it.

### Step 4 — Assemble the tables and charts automatically
Run this in a notebook cell or a Python console from the project root. It reads the published files, skips missing ones, truncates long model
outputs to keep the tables readable, and writes `reports/final_report.md`.

```python
from pathlib import Path
import pandas as pd

R = Path('reports')
MAX_CELL = 160                                    # truncate long text cells (model outputs)

SECTIONS = [
    ('A1  Cleaning counts',                          'cleaning_stats.csv'),
    ('A2  Token / packing statistics',               'token_stats.csv'),
    ('A3  Architecture audit',                       'architecture_audit.csv'),
    ('A3  Baseline outputs (10 domain prompts)',     'baseline_domain_outputs.csv'),
    ('A4  CPT training summary',                     'cpt_train_summary.csv'),
    ('A5A Perplexity: base vs CPT',                  'perplexity_comparison.csv'),
    ('A5B Catastrophic forgetting (10 general prompts)', 'catastrophic_forgetting_check.csv'),
    ('B1  Instruction dataset split',                'instruction_split_stats.csv'),
    ('B1  Instruction grounding',                    'instruction_grounding.csv'),
    ('B2  QLoRA training summary',                   'qlora_training_summary.csv'),
    ('B3  Base vs CPT vs QLoRA (10 domain prompts)', 'domain_prompt_comparison_all_models.csv'),
    ('B3  Held-out ROUGE-L / sentiment accuracy',    'b3_eval_rouge_sentiment.csv'),
    ('B3  Routing accuracy',                         'routing_accuracy.csv'),
]
IMAGES = ['cpt_loss_curve.png', 'summary_charts.png']


def md_table(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.replace(r'\s+', ' ', regex=True).str.slice(0, MAX_CELL)
    try:
        return df.to_markdown(index=False)        # needs: pip install tabulate
    except ImportError:
        return '```\n' + df.to_string(index=False) + '\n```'


lines, missing = ['# Results report (auto-assembled from reports/)\n'], []
for title, fname in SECTIONS:
    p = R / fname
    if not p.exists():
        missing.append(fname)
        continue
    lines += [f'## {title}', f'*source: `reports/{fname}`*\n', md_table(pd.read_csv(p)), '']
for img in IMAGES:
    if (R / img).exists():
        lines += [f'![{img}](reports/{img})', '']
if missing:
    lines += ['## Not yet produced', *[f'- `{m}`' for m in missing]]

(R / 'final_report.md').write_text('\n'.join(lines), encoding='utf-8')
print('sections written:', len(SECTIONS) - len(missing), '| missing:', missing)
```

If `final_report.md` ends with a "Not yet produced" list, go back to Step 2.
Open it in VS Code's Markdown preview, or convert it with `pandoc reports/final_report.md -o report.pdf`.

### Step 5 — Compute the headline numbers
Take them from the files, not from the notebook output on screen.

```python
import pandas as pd
R = 'reports/'

cs  = pd.read_csv(R + 'cleaning_stats.csv')
top = cs.iloc[1:].sort_values('removed_since_prev', ascending=False).iloc[0]
print('Largest-impact cleaning step:', top['step'], 'removed', int(top['removed_since_prev']), 'docs')

ts = pd.read_csv(R + 'token_stats.csv').iloc[0]
print('Corpus:', int(ts.total_tokens), 'tokens ->', int(ts.num_packed_sequences), 'sequences of', int(ts.max_seq_len))

ppl = pd.read_csv(R + 'perplexity_comparison.csv').iloc[0]
print(f'Perplexity {ppl.base_model_ppl:.2f} -> {ppl.cpt_model_ppl:.2f} ({ppl.ppl_reduction_percent:.1f}% reduction)')

fg = pd.read_csv(R + 'catastrophic_forgetting_check.csv')
print(fg['verdict'].str.split(' ').str[0].value_counts().to_string())      # Retained / Forgotten / Unclear

ev = pd.read_csv(R + 'b3_eval_rouge_sentiment.csv')
print(ev.pivot_table(index='task', columns='model', values='rougeL').round(3))
```

### Step 6 — Write the analysis (2–3 sentences per bullet)
Use the bullets from the notebook's "Brief analysis" cell. Each one maps to files like this:

| Bullet | Use | How to phrase it |
|---|---|---|
| Data | `cleaning_stats.csv`, `token_stats.csv` | "The *<step>* removed *N* of *M* documents, leaving *T* tokens in *S* sequences." |
| CPT | `cpt_loss_logs.csv`, `cpt_loss_curve.png`, `perplexity_comparison.csv` | "Loss fell from *a* to *b*, flattening near step *k*. Perplexity went from *x* to *y* (−*z*%)." |
| Forgetting | `catastrophic_forgetting_check.csv` | "*R*/10 general prompts retained, *F* forgotten." Read the `Unclear` rows by hand, since both models missed them. |
| Instruction data | `instruction_split_stats.csv`, `instruction_grounding.csv` | pairs per task, 80/20 split, mean grounding, and the limitation that sentiment labels are lexicon-based. |
| QLoRA | `qlora_training_summary.csv`, `b3_eval_rouge_sentiment.csv`, `routing_accuracy.csv` | why adapter B, ROUGE-L and sentiment accuracy against CPT-only, routing accuracy. |
| Qualitative | `domain_prompt_comparison_all_models.csv` | pick 2–3 of the 10 prompts and compare terminology and process steps with the source documents. Fill the `observation` column. |

Interpretation notes:
- **Perplexity** is measured on held-out sequences cut from the same documents as the training sequences, so treat the drop as an upper bound.
- **Forgetting** is a keyword check on 10 prompts. It is a screening signal, not proof.
- **ROUGE-L** on heuristic answers rewards copying from the source, so also read the generated text.
- **Small corpora:** with few documents, differences between models may be noise. Say so.

### Step 7 — Pre-submission checklist
- [ ] `reports/` has no `smoke` folder content or `synthetic_*` files in the submitted set
- [ ] Every table in the report names its source file
- [ ] The 10 domain and 10 general prompts appear only in cell 1a
- [ ] Base model, sequence length and corpus are the same in all files (Step 3)
- [ ] The `observation` column and the analysis bullets are filled with measured numbers
- [ ] `final_report.md` has no "Not yet produced" section
- [ ] The notebook runs from a fresh kernel and regenerates the same files
