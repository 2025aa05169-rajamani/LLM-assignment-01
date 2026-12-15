# %% id=a62d241c [markdown]
# ## Part A — Step 4: CPT Training Loop & Loss Analysis
#
# **Owner: Member 3.** Input: `data/packed/packed_sequences.parquet` (from M2). Output: `artifacts/cpt_model_final/` (HF checkpoint + tokenizer, consumed by M4).
#
# *Dev tip:* `LLM_SMOKE=1` runs this whole section on the tiny random synthetic checkpoint (CPU, seconds) to test the wiring.
# Smoke outputs go to `reports/smoke/` and `artifacts/cpt_model_smoke/`. **Never report smoke numbers.**

# %% id=m3set001
# ===== M3-0. Setup (self-contained: only imports from common/) =====
import os, sys, gc, math
from pathlib import Path

_root = Path.cwd()
while not (_root / 'common').exists() and _root != _root.parent:
    _root = _root.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

SMOKE = os.environ.get('LLM_SMOKE') == '1'
if SMOKE:                                   # smoke test must not need the network
    os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import pandas as pd
import torch
import matplotlib
if SMOKE:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import config as C
from common.config import CONFIG, SEED, GENERAL_PROMPTS, ensure_dirs
from common.helpers import (get_dtype, load_tokenizer, generate_text,
                            compute_perplexity, heldout_split_indices)
from common import contract_checks as cc

try:
    display
except NameError:
    display = print

ensure_dirs()
torch.manual_seed(SEED); np.random.seed(SEED)

HAS_CUDA = torch.cuda.is_available()
REPORT_DIR = C.REPORTS_DIR / ('smoke' if SMOKE else '')
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# In smoke mode the "base model" is the tiny random checkpoint (no network needed).
BASE_PATH = str(C.CPT_MODEL_DIR) if SMOKE else CONFIG['base_model_name']
CPT_OUT_DIR = C.ARTIFACTS_DIR / ('cpt_model_smoke' if SMOKE else 'cpt_model_final')
TRAIN_TMP_DIR = C.ARTIFACTS_DIR / ('cpt_run_smoke' if SMOKE else 'cpt_run')   # trainer scratch (deleted after training)

MAX_STEPS = 4 if SMOKE else CONFIG['max_cpt_steps']
LOG_STEPS = 1 if SMOKE else CONFIG['logging_steps']
EVAL_STEPS = 2 if SMOKE else CONFIG['logging_steps'] * 5
GEN_TOKENS = 8 if SMOKE else 60
DTYPE = get_dtype()
print(f'SMOKE={SMOKE}  CUDA={HAS_CUDA}  dtype={DTYPE}  base={BASE_PATH}  out={CPT_OUT_DIR}')


def free_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()


def load_model(path, device_map=None):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=DTYPE if HAS_CUDA else torch.float32,
        device_map=device_map, trust_remote_code=True)


# %% id=m3set002
# ===== M3-1. Validate upstream handoff (M2 -> M3) =====
if SMOKE and not C.PACKED_PARQUET.exists():
    raise FileNotFoundError('Run: python tools/make_synthetic_data.py --tiny-model')
cc.check_packed_dataset()
tokenizer = load_tokenizer(str(C.CPT_MODEL_DIR) if SMOKE else None)   # base tokenizer; never swap
print('Packed dataset OK. Tokenizer vocab size:', len(tokenizer))

# %% id=34d1ca40
# ===== 9. Build dataset, deterministic split and trainer with loss callback =====
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, TrainerCallback, DataCollatorForLanguageModeling


class PackedTokenDataset(Dataset):
    """Rows of the packed parquet (each exactly max_seq_len ids). Labels are set by the collator."""
    def __init__(self, parquet_path: Path):
        self.ids = pd.read_parquet(parquet_path)['input_ids'].tolist()
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, idx):
        return {'input_ids': torch.tensor(self.ids[idx], dtype=torch.long)}


class LossLoggerCallback(TrainerCallback):
    def __init__(self):
        self.logs, self.eval_logs = [], []
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        if 'loss' in logs:
            self.logs.append({'step': state.global_step, 'loss': logs['loss'],
                              'learning_rate': logs.get('learning_rate')})
        if 'eval_loss' in logs:
            self.eval_logs.append({'step': state.global_step, 'eval_loss': logs['eval_loss']})


dataset = PackedTokenDataset(C.PACKED_PARQUET)
# CONTRACT: the held-out set must be identical for training-time eval (here) and Step 5 perplexity.
train_idx, eval_idx = heldout_split_indices(len(dataset), CONFIG['eval_split_ratio'], SEED)
train_subset = torch.utils.data.Subset(dataset, train_idx)
eval_subset = torch.utils.data.Subset(dataset, eval_idx)
print(f'sequences: total={len(dataset)} train={len(train_subset)} held-out={len(eval_subset)}')
if len(train_subset) == 0 or len(eval_subset) == 0:
    raise ValueError(f'Need at least 2 packed sequences (got {len(dataset)}). Is the corpus too small, '
                     'or is this a stale packed_sequences.parquet from M2?')

base_model = load_model(BASE_PATH)
base_model.config.use_cache = False
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
loss_cb = LossLoggerCallback()

use_bf16 = HAS_CUDA and torch.cuda.is_bf16_supported()
args = TrainingArguments(
    output_dir=str(TRAIN_TMP_DIR),
    per_device_train_batch_size=CONFIG['per_device_train_batch_size'],
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'] if not SMOKE else 1,
    learning_rate=CONFIG['cpt_learning_rate'],
    warmup_steps=max(1, int(CONFIG['cpt_warmup_ratio'] * MAX_STEPS)),
    lr_scheduler_type='cosine',
    max_steps=MAX_STEPS,
    logging_steps=LOG_STEPS,
    eval_strategy='steps',
    eval_steps=EVAL_STEPS,
    # Storage policy (5-10 GB volume): no optimizer-state checkpoints; the final model is saved explicitly below.
    save_strategy='no',
    bf16=use_bf16,
    fp16=HAS_CUDA and not use_bf16,
    gradient_checkpointing=HAS_CUDA,
    seed=SEED,
    data_seed=SEED,
    report_to=[],
    use_cpu=not HAS_CUDA,
)

trainer = Trainer(
    model=base_model,
    args=args,
    train_dataset=train_subset,
    eval_dataset=eval_subset,
    processing_class=tokenizer,          # `tokenizer=` was removed in transformers v5
    data_collator=data_collator,
    callbacks=[loss_cb],
)
print('Trainer ready. Run trainer.train() in next cell.')

# %% id=cc491398
# ===== 10. Run CPT training, then save the final model + tokenizer =====
train_result = trainer.train()
print(train_result)

CPT_OUT_DIR.mkdir(parents=True, exist_ok=True)
trainer.model.config.use_cache = True
trainer.model.save_pretrained(CPT_OUT_DIR)       # safetensors weights only (no optimizer state)
tokenizer.save_pretrained(CPT_OUT_DIR)
print('Saved CPT model to:', CPT_OUT_DIR.resolve())

# Free the trainer, optimizer and training model BEFORE the evaluation step (VRAM / RAM).
import shutil
final_eval = trainer.evaluate() if len(eval_subset) else {}
train_summary = {'train_runtime_s': train_result.metrics.get('train_runtime'),
                 'final_train_loss': train_result.metrics.get('train_loss'),
                 'final_eval_loss': final_eval.get('eval_loss'),
                 'steps': MAX_STEPS, 'peak_vram_gb': (torch.cuda.max_memory_allocated() / 1024**3) if HAS_CUDA else None}
del trainer, base_model
free_gpu()
shutil.rmtree(TRAIN_TMP_DIR, ignore_errors=True)
pd.DataFrame([train_summary]).to_csv(REPORT_DIR / 'cpt_train_summary.csv', index=False)
print(train_summary)

# %% id=841ca46c
# ===== 11. Plot loss curve and identify plateau =====
loss_df = pd.DataFrame(loss_cb.logs)
loss_df.to_csv(REPORT_DIR / 'cpt_loss_logs.csv', index=False)
eval_loss_df = pd.DataFrame(loss_cb.eval_logs)
if len(eval_loss_df):
    eval_loss_df.to_csv(REPORT_DIR / 'cpt_eval_loss_logs.csv', index=False)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(loss_df['step'], loss_df['loss'], label='train loss', alpha=0.5)
if len(loss_df) >= 5:
    ax.plot(loss_df['step'], loss_df['loss'].rolling(5, min_periods=1).mean(), label='train loss (rolling 5)')
if len(eval_loss_df):
    ax.plot(eval_loss_df['step'], eval_loss_df['eval_loss'], 'o--', label='held-out loss')

plateau_step = None
if len(loss_df) >= 10:
    rolling = loss_df['loss'].rolling(5).mean()
    rel_change = (rolling.diff().abs() / rolling.shift(1)).rolling(3).mean()   # relative change of the smoothed loss
    flat = rel_change[rel_change < 0.01]
    plateau_step = int(loss_df.loc[flat.index[0], 'step']) if len(flat) else None
    if plateau_step is not None:
        ax.axvline(plateau_step, color='r', ls=':', label=f'plateau ~ step {plateau_step}')
ax.set_title('CPT Training Loss vs Step'); ax.set_xlabel('Training step'); ax.set_ylabel('Loss')
ax.grid(True); ax.legend()
fig.savefig(REPORT_DIR / 'cpt_loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()

if len(loss_df):
    first, last = loss_df['loss'].iloc[0], loss_df['loss'].iloc[-1]
    print(f'Loss: first={first:.3f} -> last={last:.3f} ({(first - last) / first * 100:.1f}% lower)')
print('Plateau (smoothed loss changing < 1% per log step):',
      plateau_step if plateau_step is not None else 'not reached / not enough points')

# %% id=m3val001
# ===== M3-2. Validate the handoff (M3 -> M4) =====
if SMOKE:
    print('SMOKE: real checkpoint check skipped; smoke model saved to', CPT_OUT_DIR)
    assert (CPT_OUT_DIR / 'config.json').exists() and (CPT_OUT_DIR / 'tokenizer_config.json').exists()
else:
    cc.check_cpt_checkpoint()
    print('cpt_model_final passes the contract check.')

# %% id=099c0941 [markdown]
# ## Part A — Step 5A: Evaluation (Domain Perplexity)
# Base vs CPT perplexity on the **same** held-out packed sequences used during training (`heldout_split_indices`).

# %% id=9a84f989
# ===== 12. Perplexity evaluation loop: base vs CPT =====
packed_eval = [dataset[i]['input_ids'].tolist() for i in eval_idx]

# Load one model at a time to stay within VRAM/RAM limits.
base_eval_model = load_model(BASE_PATH, device_map='auto' if HAS_CUDA else None)
base_ppl = compute_perplexity(base_eval_model, packed_eval)
free_gpu()

cpt_eval_model = load_model(CPT_OUT_DIR, device_map='auto' if HAS_CUDA else None)
cpt_ppl = compute_perplexity(cpt_eval_model, packed_eval)

ppl_drop_pct = ((base_ppl - cpt_ppl) / base_ppl * 100.0) if base_ppl > 0 else 0.0
ppl_df = pd.DataFrame([{
    'base_model_ppl': base_ppl,
    'cpt_model_ppl': cpt_ppl,
    'ppl_reduction_percent': ppl_drop_pct,
    'n_heldout_sequences': len(packed_eval),
    'seq_len': CONFIG['max_seq_len'],
}])
ppl_df.to_csv(REPORT_DIR / 'perplexity_comparison.csv', index=False)
display(ppl_df)

if not SMOKE:
    verdict = 'improved' if cpt_ppl < base_ppl else 'did NOT improve'
    print(f'Domain perplexity {verdict}: {base_ppl:.2f} -> {cpt_ppl:.2f} ({ppl_drop_pct:.1f}% change). '
          'Note: the held-out sequences come from the same documents as the training sequences, '
          'so treat the improvement as an upper bound.')

# %% id=7ae0b50f [markdown]
# ## Part A — Step 5B: Catastrophic Forgetting Check
# Same three general-knowledge prompts (`GENERAL_PROMPTS`) for base and CPT. The verdict comes from a keyword check
# on the **continuation** (not the prompt) and must still be reviewed by a human.

# %% id=72747af2
# ===== 13. General-domain prompt retention check =====
EXPECTED = {                      # prompt -> acceptable substrings in the continuation
    'The capital of France is...': ['paris'],
    'Water boils at...': ['100', '212'],
    'The speed of light is approximately...': ['299', '300,000', '3 x 10', '3×10', '3.0', '186,000'],
}


def continuation(full_text: str, prompt: str) -> str:
    return full_text[len(prompt):] if full_text.startswith(prompt) else full_text


def hit(text: str, prompt: str) -> bool:
    return any(k in text.lower() for k in EXPECTED.get(prompt, []))


rows = []
for gp in GENERAL_PROMPTS:
    base_out = continuation(generate_text(base_eval_model, tokenizer, gp, max_new_tokens=GEN_TOKENS), gp)
    cpt_out = continuation(generate_text(cpt_eval_model, tokenizer, gp, max_new_tokens=GEN_TOKENS), gp)
    b_ok, c_ok = hit(base_out, gp), hit(cpt_out, gp)
    if c_ok:
        verdict = 'Retained'
    elif b_ok:
        verdict = 'Forgotten'                 # base knew it, CPT lost it
    else:
        verdict = 'Unclear (base also missed) - review manually'
    rows.append({'prompt': gp, 'base_output': base_out, 'cpt_output': cpt_out,
                 'base_has_answer': b_ok, 'cpt_has_answer': c_ok, 'verdict': verdict})

forget_df = pd.DataFrame(rows)
forget_df.to_csv(REPORT_DIR / 'catastrophic_forgetting_check.csv', index=False)
display(forget_df)
print('Retained:', int((forget_df.verdict == 'Retained').sum()), '/', len(forget_df))

del base_eval_model, cpt_eval_model
free_gpu()
