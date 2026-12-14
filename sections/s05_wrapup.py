# %% id=m5res001 [markdown]
# # Consolidated Results & Final Analysis (Member 4; all members review)
#
# This section only **reads report files** written by the other sections (no cross-section variables), so it can be re-run on its own.
# Missing files are reported, not fatal.

# %% id=m5res002
# ===== Consolidated results tables (reads reports/*.csv) =====
import sys
from pathlib import Path
import pandas as pd

_root = Path.cwd()
if not (_root / 'common').exists():
    _root = _root.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
from common import config as C

try:
    display
except NameError:
    def display(x):
        print(x.to_string() if hasattr(x, 'to_string') else x)

R = C.REPORTS_DIR
TABLES = [
    ('A1  Cleaning counts (Member 1)',               'cleaning_stats.csv'),
    ('A2  Token / packing statistics (Member 2)',    'token_stats.csv'),
    ('A3  Architecture audit (Member 2)',            'architecture_audit.csv'),
    ('A5A Perplexity: base vs CPT (Member 3)',       'perplexity_comparison.csv'),
    ('A5B Catastrophic forgetting (Member 3)',       'catastrophic_forgetting_check.csv'),
    ('B1  Instruction dataset split',                'instruction_split_stats.csv'),
    ('B2  QLoRA training summary',                   'qlora_training_summary.csv'),
    ('B3  Held-out ROUGE-L / sentiment accuracy',    'b3_eval_rouge_sentiment.csv'),
    ('B3  Routing accuracy',                         'routing_accuracy.csv'),
    ('C1  Decoding speed / diversity',               'partc_decoding_speed.csv'),
    ('C2  Speculative decoding',                     'partc_speculative_benchmark.csv'),
    ('C3  Quantization & cost (3 configs)',          'partc_cost_benchmark.csv'),
    ('C3  Production: adapter + 4-bit + speculative', 'partc_adapter_quant_speculative.csv'),
]
missing = []
for title, fname in TABLES:
    p = R / fname
    if p.exists():
        print('\n' + '=' * 90 + f'\n{title}   [{fname}]\n' + '=' * 90)
        display(pd.read_csv(p))
    else:
        missing.append(fname)
print('\nNot yet produced:', missing if missing else 'none')

# %% id=m5chart001
# ===== Charts: loss curve, decoding speed, cost per 1M tokens =====
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 3, figsize=(17, 4))

p = R / 'cpt_loss_logs.csv'
if p.exists():
    d = pd.read_csv(p); ax[0].plot(d['step'], d['loss']); ax[0].set_title('CPT loss vs step')
    ax[0].set_xlabel('step'); ax[0].set_ylabel('loss'); ax[0].grid(True)
else:
    ax[0].text(0.5, 0.5, 'cpt_loss_logs.csv\nnot found', ha='center'); ax[0].set_axis_off()

p = R / 'partc_decoding_speed.csv'
if p.exists():
    d = pd.read_csv(p); ax[1].bar(d['strategy'], d['mean_tok_per_s']); ax[1].set_title('C1: throughput by decoding strategy')
    ax[1].set_ylabel('tokens / s'); ax[1].tick_params(axis='x', rotation=45)
else:
    ax[1].text(0.5, 0.5, 'partc_decoding_speed.csv\nnot found', ha='center'); ax[1].set_axis_off()

p = R / 'partc_all_configs.csv'
if p.exists():
    d = pd.read_csv(p).dropna(subset=['cost_per_1M_inr_T4'])
    ax[2].bar(range(len(d)), d['cost_per_1M_inr_T4']); ax[2].set_xticks(range(len(d)))
    ax[2].set_xticklabels([c.replace(' (', '\n(') for c in d['configuration']], rotation=30, ha='right', fontsize=7)
    ax[2].set_title('C3: cost per 1M tokens (INR, T4 rate)'); ax[2].set_ylabel('INR')
else:
    ax[2].text(0.5, 0.5, 'partc_all_configs.csv\nnot found', ha='center'); ax[2].set_axis_off()
plt.tight_layout()
plt.savefig(R / 'summary_charts.png', dpi=120)
plt.show()

# %% id=m5ana001 [markdown]
# ## Brief analysis (team to complete after the real run)
#
# > Fill each bullet in 2-3 sentences using **measured** numbers from the tables above. Do not copy numbers from smoke/synthetic runs.
#
# - **Data (A1/A2):** which cleaning step removed the most documents and why; final corpus size in tokens.
# - **CPT (A4/A5):** loss decrease and plateau step; base vs CPT perplexity and % reduction; forgetting verdict and its cause.
# - **Instruction data (B1):** dataset size per task, grounding score, known weaknesses (lexicon-based sentiment labels, heuristic questions).
# - **QLoRA (B2/B3):** why adapter B; ROUGE-L / sentiment accuracy vs CPT-only; qualitative differences on the 3 domain prompts; routing accuracy.
# - **Inference (C1-C3):** chosen decoding strategy (100-word note), speculative speed-up and whether outputs were identical, 4-bit VRAM saving
#   and throughput change, cost per 1M tokens on T4/A100, and the **recommended deployment configuration** with its quality trade-off.
# - **Limitations & next steps:** corpus size, synthetic-label noise, single adapter capacity tested, no human evaluation.

# %% id=m5rec001 [markdown]
# ## Final deployment recommendation (2-3 sentences, complete after measuring)
#
# *Template:* "We recommend **<configuration>** for the <manufacturing> assistant: it needs **<X> GB** VRAM and reaches **<Y> tok/s**, i.e.
# **Rs <Z> per 1M tokens on a T4** (Rs <W> on A100), at a ROUGE-L of **<Q>** versus references (**<delta>** vs the bf16 baseline). The
# fine-tuned adapter on the 4-bit CPT model with speculative decoding is the realistic production setup because <reason from the data>."

# %% id=m5team001 [markdown]
# ## Team assignment (4 members)
#
# - **Member 1**: Data collection, extraction, cleaning stats and impact analysis (`sections/s01_data_cleaning.py`)
# - **Member 2**: Tokenization, packing, architecture audit, baseline outputs (`sections/s02_tokenize_model.py`)
# - **Member 3**: CPT training, loss curve, perplexity and forgetting evaluation (`sections/s03_cpt_eval.py`)
# - **Member 4**: Instruction dataset, QLoRA SFT, adapter routing, Part C inference optimisation (`sections/s04_qlora_inference.py`, this file)
#
# All members jointly review the final notebook, charts and conclusions (see `CONTRACT.md`).

# %% id=m5chk001 [markdown]
# ## Final checklist
#
# **Part A**
# - [ ] Cleaning counts before/after each step; largest-impact step identified
# - [ ] BOS/EOS tokenization + fixed-length packing; token stats table
# - [ ] Architecture audit table; `lm_head` vs vocab check; baseline outputs on 3 domain prompts
# - [ ] CPT loss callback + curve + plateau; CPT checkpoint + tokenizer saved
# - [ ] Base vs CPT perplexity table; catastrophic forgetting table with verdicts
#
# **Part B**
# - [ ] Instruction JSONL (`instruction`, `response`) with exact prompt template documented; 80/20 split counts reported
# - [ ] QLoRA adapter (chosen config justified) trained with chat template; adapter saved
# - [ ] Base vs CPT vs QLoRA on the same 3 domain prompts + observations
# - [ ] Multi-adapter routing demo using `model.set_adapter()` (qa / summarization / sentiment)
#
# **Part C**
# - [ ] C1: 5 decoding configs (Temp x3) x 3 prompts, `max_new_tokens=150`, text + speed recorded; 100-word analysis
# - [ ] C2: speculative decoding (draft smaller than target, both in VRAM); throughput/latency change + quality notes
# - [ ] C3: bf16 vs 4-bit NF4 vs 4-bit + speculative on 10 prompts: peak VRAM, tok/s, cost per 1M tokens; 2-3 sentence recommendation
# - [ ] C3: fine-tuned adapter + 4-bit + speculative benchmark vs base-model configurations
#
# **Submission**
# - [ ] Remove `synthetic_*` data; run the whole notebook from a fresh kernel on the real corpus
