# %% id=m4set001 [markdown]
# # Part B — Instruction Fine-Tuning with QLoRA (Member 4)
#
# **Inputs (from other members, via files only):** `data/processed_txt/*.txt` (M1) and `artifacts/cpt_model_final/` (M3).
# **Outputs:** `data/instruction/instructions_{train,eval}.jsonl`, adapters under `artifacts/adapters/`, reports in `reports/`.
#
# *Dev tip:* `LLM_SMOKE=1` runs this whole section on the tiny random synthetic checkpoint (CPU is fine, ~minutes)
# to test the wiring. Smoke outputs go to `reports/smoke/` and `artifacts/adapters_smoke/`. **Never report smoke numbers.**

# %% id=m4set002
# ===== M4-0. Section setup (imports only from common/; no variables from other sections) =====
import gc, json, math, os, random, re, sys, time
from pathlib import Path

_root = Path.cwd()
if not (_root / 'common').exists():
    _root = _root.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

if os.environ.get('LLM_SMOKE') == '1':          # smoke test must not need the network
    os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import pandas as pd
import torch

from common import config as C
from common import contract_checks as cc
from common.helpers import load_tokenizer, load_base_model, load_cpt_model

try:
    display
except NameError:  # running as a plain script
    def display(x):
        print(x.to_string() if hasattr(x, 'to_string') else x)

C.ensure_dirs()
random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)

SMOKE = os.environ.get('LLM_SMOKE') == '1'
HAS_CUDA = torch.cuda.is_available()
try:
    import bitsandbytes  # noqa: F401
    HAS_BNB = True
except Exception:
    HAS_BNB = False
USE_4BIT = HAS_CUDA and HAS_BNB and not SMOKE

MAX_NEW = 16 if SMOKE else 150          # Part C requires max_new_tokens=150
REPORT_DIR = C.REPORTS_DIR / ('smoke' if SMOKE else '')
ADAPTER_ROOT = C.ARTIFACTS_DIR / ('adapters_smoke' if SMOKE else 'adapters')
MAIN_ADAPTER = (ADAPTER_ROOT / 'balanced_adapter_final') if SMOKE else C.ADAPTER_DIR
TRAIN_JSONL = (C.INSTR_DIR / 'smoke_train.jsonl') if SMOKE else C.INSTR_TRAIN_JSONL
EVAL_JSONL = (C.INSTR_DIR / 'smoke_eval.jsonl') if SMOKE else C.INSTR_EVAL_JSONL
for _d in (REPORT_DIR, ADAPTER_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

print(f'SMOKE={SMOKE}  CUDA={HAS_CUDA}  bitsandbytes={HAS_BNB}  4-bit enabled={USE_4BIT}')
print('model:', C.CONFIG['base_model_name'], '| reports ->', REPORT_DIR)

# Upstream contract checks (fail fast with a clear message)
print('clean corpus docs:', cc.check_clean_corpus())
print('CPT checkpoint   :', cc.check_cpt_checkpoint())

# ONE tokenizer for everything (the base model's). SMOKE: the identical copy saved next to the tiny checkpoint (offline).
tok = load_tokenizer(str(C.CPT_MODEL_DIR) if SMOKE else None)

# %% id=m4set003
# ===== M4-1. Shared helpers for Part B and Part C =====
GREEDY = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)


def free_memory():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()


def make_bnb():
    """4-bit NF4 config exactly as required by the assignment (Part C Step 3)."""
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)


def load_model(kind='base', quant=False):
    """kind: 'base' (pretrained, Part A baseline) or 'cpt' (Part A CPT checkpoint). SMOKE: tiny stand-in for both."""
    kw = {'quantization_config': make_bnb()} if quant else {}
    if SMOKE or kind == 'cpt':
        return load_cpt_model(**kw)
    return load_base_model(**kw)


def chat_generate(model, tokenizer, prompt, max_new_tokens=150, **gen_kwargs):
    """Generate with the model's chat template. Returns (text, n_new_tokens). Defaults to clean greedy decoding."""
    msgs = [{'role': 'user', 'content': prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    kw = {**GREEDY, **gen_kwargs}
    model.eval()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **kw)
    new_ids = out[0, inputs['input_ids'].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), int(new_ids.shape[0])


_WORD = re.compile(r'\w+')


def _toks(s):
    return _WORD.findall(s.lower())


def rouge_l(pred, ref):
    """ROUGE-L F1 (token LCS). Dependency-free."""
    a, b = _toks(pred), _toks(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def distinct_n(text, n=2):
    t = _toks(text)
    grams = [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


STOP = set('the a an and or of to in on for with is are was were be by as at it this that from which can may also such than into their its not but'.split())


def grounding(response, source):
    """Share of the response's content words that occur in the source text (cheap faithfulness proxy)."""
    src = set(_toks(source))
    words = [w for w in _toks(response) if len(w) > 3 and w not in STOP]
    return sum(w in src for w in words) / len(words) if words else 0.0

# %% id=m4b1h001 [markdown]
# ## Part B — B1: Instruction Dataset Creation (Fully Local)
#
# **Source:** the cleaned `.txt` corpus from Part A, Step 1. **No external API is used.**
#
# **Method — hybrid, fully local**
# 1. *Heuristic generation* (deterministic, grounded by construction) for three tasks, so every task adapter in B3 has data:
#    **qa** (question → source sentence), **summarization** (passage → lead sentence(s)), **sentiment** (statement → Positive/Negative/Neutral
#    using a small lexicon of manufacturing cue words).
# 2. *Local-LLM generation* with the exact prompt template below, run by the CPT model itself, then filtered with a grounding
#    check (≥ 50% of the answer's content words must appear in the source chunk) to drop hallucinations.
#
# **Quality filters:** min length, exact + instruction-level de-duplication, grounding, cap per task.
# **Split:** stratified 80/20 per task so every task has evaluation data. **Known limitation:** heuristic sentiment labels are lexicon-based
# (noisy); report this honestly in the analysis.

# %% id=m4b1c001
# ===== B1-a. Prompt template + heuristic generators =====
PROMPT_TEMPLATE = (
    'Read the text below and generate {n} instruction-response pairs in JSON list format. '
    'Use ONLY facts from the text. Each item must have keys: instruction, response.\n\n'
    'TEXT:\n{chunk}'
)
(REPORT_DIR / 'b1_prompt_template.txt').write_text(PROMPT_TEMPLATE, encoding='utf-8')
print('--- exact LLM prompt template used for B1 ---')
print(PROMPT_TEMPLATE)

MAX_PER_TASK = 600          # "suitable size" for a 1.5B model: ~1-2k pairs total
LLM_CHUNKS_MAX = 120        # bound local-LLM generation time
USE_LLM_GEN = not SMOKE

POS = {'reduces', 'reduce', 'improves', 'improve', 'extends', 'lowers', 'shortens', 'stable', 'predictable',
       'helps', 'recommended', 'effective', 'highlights', 'guides', 'ensures', 'allow', 'allows', 'balanced', 'uniform'}
NEG = {'failure', 'defects', 'defect', 'downtime', 'breakdowns', 'breakdown', 'stoppages', 'warpage', 'flash',
       'starvation', 'blocking', 'escape', 'escapes', 'missed', 'shortages', 'slow', 'losses', 'loss', 'unplanned',
       'blocked', 'insufficient', 'excessive', 'drift', 'holds', 'alarms'}

COPULA = re.compile(r'^(?P<subj>[A-Z][A-Za-z0-9\-\(\), ]{2,70}?) (?P<verb>is|are) (?P<rest>.{15,})$')


def sentences(text):
    text = re.sub(r'--- PAGE \d+ ---', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text) if len(s.split()) >= 6]


def qa_row(s, k):
    m = COPULA.match(s)
    if m:
        subj = m.group('subj')
        subj = subj if subj[:2].isupper() else subj[0].lower() + subj[1:]
        verb = m.group('verb')
        q = [f'What {verb} {subj}?', f'Define {subj} according to the text.', f'Explain what {subj} {verb}.'][k % 3]
    else:
        topic = ' '.join(s.split()[:5]).rstrip(',;:')
        q = [f'What does the text state about "{topic}..."?',
             f'Explain the following point from the document: "{topic}..."',
             f'What should I know about "{topic}..."?'][k % 3]
    return {'instruction': q, 'response': s, 'task': 'qa'}


def sentiment_row(s):
    w = set(_toks(s))
    pos, neg = sorted(w & POS), sorted(w & NEG)
    label = 'Positive' if len(pos) > len(neg) else 'Negative' if len(neg) > len(pos) else 'Neutral'
    cues = (pos if label == 'Positive' else neg if label == 'Negative' else [])
    resp = f'Sentiment: {label}' + (f' (cues: {", ".join(cues[:3])})' if cues else '')
    return {'instruction': 'Classify the tone of the following statement from a manufacturing document as '
                           f'Positive, Negative, or Neutral.\n\nStatement: {s}', 'response': resp, 'task': 'sentiment'}


def summarization_rows(sents, window=4):
    wins = [sents[i:i + window] for i in range(0, len(sents) - window + 1, window)]
    if not wins and len(sents) >= 3:
        wins = [sents]
    rows = []
    for win in wins:
        resp = win[0] if len(win[0].split()) >= 12 else ' '.join(win[:2])
        rows.append({'instruction': 'Summarize the following passage in one or two sentences.\n\n' + ' '.join(win),
                     'response': resp, 'task': 'summarization'})
    return rows


def chunk_text(text, max_chars=2500):
    text = re.sub(r'\s+', ' ', re.sub(r'--- PAGE \d+ ---', ' ', text)).strip()
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def parse_json_list(text):
    try:
        a, b = text.find('['), text.rfind(']')
        if a != -1 and b > a:
            data = json.loads(text[a:b + 1])
            return [x for x in data if isinstance(x, dict)]
    except Exception:
        pass
    return []

# %% id=m4b1g001
# ===== B1-b. Generate (heuristic + local LLM) =====
clean_docs = {p.name: p.read_text(encoding='utf-8', errors='ignore') for p in sorted(C.PROCESSED_TXT_DIR.glob('*.txt'))}

rows = []
for name, text in clean_docs.items():
    sents = sentences(text)
    sent_rows = [sentiment_row(s) for s in sents]
    n_nonneutral = sum(r['response'] != 'Sentiment: Neutral' for r in sent_rows)
    kept_neutral = 0
    for k, (s, sr) in enumerate(zip(sents, sent_rows)):
        rows.append({**qa_row(s, k), 'source': name})
        if sr['response'] != 'Sentiment: Neutral' or kept_neutral < max(1, n_nonneutral):   # balance neutrals
            rows.append({**sr, 'source': name})
            kept_neutral += sr['response'] == 'Sentiment: Neutral'
    rows += [{**r, 'source': name} for r in summarization_rows(sents)]
print('heuristic pairs:', len(rows))

llm_rows = []
if USE_LLM_GEN:
    gen_model = load_cpt_model()
    chunks = [(n, ch) for n, t in clean_docs.items() for ch in chunk_text(t)]
    random.Random(C.SEED).shuffle(chunks)
    t0 = time.time()
    for n, ch in chunks[:LLM_CHUNKS_MAX]:
        out, _ = chat_generate(gen_model, tok, PROMPT_TEMPLATE.format(n=8, chunk=ch), max_new_tokens=700)
        for x in parse_json_list(out):
            ins, rsp = str(x.get('instruction', '')).strip(), str(x.get('response', '')).strip()
            if len(ins) > 10 and len(rsp) > 20 and grounding(rsp, ch) >= 0.5:
                llm_rows.append({'instruction': ins, 'response': rsp, 'task': 'qa', 'source': n})
    del gen_model
    free_memory()
    print(f'LLM-generated grounded pairs: {len(llm_rows)} from {min(len(chunks), LLM_CHUNKS_MAX)} chunks in {time.time() - t0:.0f}s')
else:
    print('LLM generation skipped (SMOKE).')

# %% id=m4b1s001
# ===== B1-c. Filter, de-duplicate, stratified 80/20 split, save JSONL =====
df = pd.DataFrame(rows + llm_rows)
n_raw = len(df)
df = df[(df['instruction'].str.len() > 10) & (df['response'].str.len() > 20)]
df = df.drop_duplicates(subset=['instruction', 'response']).drop_duplicates(subset=['instruction'])
n_clean = len(df)

tr_parts, ev_parts = [], []
for task, g in df.groupby('task'):
    g = g.sample(frac=1.0, random_state=C.SEED).head(MAX_PER_TASK)
    n_ev = max(1, int(round(C.CONFIG['instruction_split_ratio'] * len(g)))) if len(g) >= 5 else 0
    ev_parts.append(g.iloc[:n_ev]); tr_parts.append(g.iloc[n_ev:])
train_df = pd.concat(tr_parts).sample(frac=1.0, random_state=C.SEED).reset_index(drop=True)
eval_df = pd.concat(ev_parts).sample(frac=1.0, random_state=C.SEED).reset_index(drop=True)

cols = ['instruction', 'response', 'task', 'source']
train_df[cols].to_json(TRAIN_JSONL, orient='records', lines=True, force_ascii=False)
eval_df[cols].to_json(EVAL_JSONL, orient='records', lines=True, force_ascii=False)

src_text = {n: t for n, t in clean_docs.items()}
all_df = pd.concat([train_df.assign(split='train'), eval_df.assign(split='eval')])
all_df['grounding'] = [grounding(r.response, src_text.get(r.source, '')) for r in all_df.itertuples()]

split_stats = (all_df.groupby(['task', 'split']).size().unstack(fill_value=0)
               .assign(total=lambda d: d.sum(axis=1)))
split_stats.loc['ALL'] = split_stats.sum()
split_stats.to_csv(REPORT_DIR / 'instruction_split_stats.csv')
all_df.groupby('task')['grounding'].agg(['mean', 'min']).to_csv(REPORT_DIR / 'instruction_grounding.csv')

print(f'raw={n_raw}  after quality filters+dedup={n_clean}  -> train={len(train_df)}  eval={len(eval_df)} '
      f'({len(eval_df) / max(1, len(train_df) + len(eval_df)):.0%} eval)')
display(split_stats)
display(all_df.groupby('task')['grounding'].agg(['mean', 'min']))
if not SMOKE:
    print('contract (train, eval):', cc.check_instruction_data())

# %% id=m4b2h001 [markdown]
# ## Part B — B2: QLoRA Fine-Tuning (adapter configurations)
#
# Stack: `transformers` + `peft` + `bitsandbytes` (4-bit NF4) + `trl.SFTTrainer`, formatted with the **model's chat template**
# (prompt/completion conversational format → loss only on the assistant answer).
#
# | Adapter | LoRA rank *r* | alpha | Target modules | Expected effect |
# |---|---|---|---|---|
# | **A — Low capacity** | 4 | 8 | `q_proj`, `v_proj` | Fewest trainable params, fastest, least forgetting; may under-fit new formats |
# | **B — Balanced (chosen)** | 16 | 32 | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Good quality/memory trade-off; stable default for ~1–2k examples |
# | **C — High capacity** | 64 | 128 | all attention + MLP (`gate/up/down_proj`) | Most expressive; slower, bigger adapter, higher over-fit risk on small data |
#
# **Choice: Adapter B.** The dataset is small (~1–2k pairs), so very high capacity mostly over-fits while very low capacity
# under-fits the response format; B is the standard balanced setting. Alpha = 2×r keeps the effective LoRA scale constant across
# configurations so they are comparable.

# %% id=m4b2c001
# ===== B2-a. Adapter configs + training function =====
ADAPTER_CONFIGS = {
    'A_low':      dict(r=4,  lora_alpha=8,   target_modules=['q_proj', 'v_proj']),
    'B_balanced': dict(r=16, lora_alpha=32,  target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']),
    'C_high':     dict(r=64, lora_alpha=128, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                                             'gate_proj', 'up_proj', 'down_proj']),
}
CHOSEN = 'B_balanced'
TRAIN_TASK_ADAPTERS = True      # qa / summarization / sentiment adapters for B3 routing
FORCE_RETRAIN = False


def to_chat_dataset(df_):
    from datasets import Dataset
    return Dataset.from_list([
        {'prompt': [{'role': 'user', 'content': r.instruction}],
         'completion': [{'role': 'assistant', 'content': r.response}]} for r in df_.itertuples()])


def train_adapter(name, tr_df, ev_df, out_dir, cfg_name=CHOSEN, epochs=None):
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer
    out_dir = Path(out_dir)
    if (out_dir / 'adapter_config.json').exists() and not FORCE_RETRAIN:
        print(f'[{name}] adapter exists -> skip (set FORCE_RETRAIN=True to retrain)')
        return None
    free_memory()
    if HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()
    model = load_model('cpt', quant=USE_4BIT)           # adapter is trained ON TOP of the CPT checkpoint
    if USE_4BIT:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_cfg = LoraConfig(bias='none', task_type='CAUSAL_LM', lora_dropout=0.05, **ADAPTER_CONFIGS[cfg_name])
    args = SFTConfig(
        output_dir=str(ADAPTER_ROOT / f'{name}_run'),
        num_train_epochs=epochs or C.CONFIG['qlora_epochs'],
        max_steps=2 if SMOKE else -1,
        per_device_train_batch_size=C.CONFIG['qlora_batch_size'],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if SMOKE else C.CONFIG['qlora_grad_accum'],
        learning_rate=C.CONFIG['qlora_learning_rate'],
        lr_scheduler_type='cosine',
        logging_steps=1 if SMOKE else 5,
        eval_strategy='no' if (SMOKE or len(ev_df) == 0) else 'epoch',
        save_strategy='no',                                # storage cap: we save only the final adapter
        bf16=HAS_CUDA and torch.cuda.is_bf16_supported(),
        use_cpu=not HAS_CUDA,
        gradient_checkpointing=HAS_CUDA,
        max_length=min(C.CONFIG['max_seq_len'], 256) if SMOKE else C.CONFIG['max_seq_len'],
        report_to='none',
        seed=C.SEED,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=to_chat_dataset(tr_df),
                         eval_dataset=to_chat_dataset(ev_df) if args.eval_strategy != 'no' else None,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.model.print_trainable_parameters()
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    trainer.model.save_pretrained(out_dir)
    log = pd.DataFrame(trainer.state.log_history)
    log.to_csv(REPORT_DIR / f'qlora_{name}_log.csv', index=False)
    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    info = {'adapter': name, 'config': cfg_name, 'n_train_pairs': len(tr_df), 'trainable_params': n_train,
            'train_seconds': round(secs, 1),
            'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1024**3, 2) if HAS_CUDA else float('nan'),
            'final_train_loss': float(log['loss'].dropna().iloc[-1]) if 'loss' in log and log['loss'].notna().any() else float('nan'),
            'final_eval_loss': float(log['eval_loss'].dropna().iloc[-1]) if 'eval_loss' in log and log['eval_loss'].notna().any() else float('nan')}
    del trainer, model
    free_memory()
    return info

# %% id=m4b2t001
# ===== B2-b. Train the main (all-task) adapter + task-specific adapters =====
train_df_ = pd.read_json(TRAIN_JSONL, lines=True)
eval_df_ = pd.read_json(EVAL_JSONL, lines=True)

train_infos = []
info = train_adapter('balanced', train_df_, eval_df_, MAIN_ADAPTER)          # main adapter = deliverable of B2
if info: train_infos.append(info)

TASK_ADAPTER_DIRS = {}
if TRAIN_TASK_ADAPTERS:
    for task in ['qa', 'summarization', 'sentiment']:
        tr_t, ev_t = train_df_[train_df_.task == task], eval_df_[eval_df_.task == task]
        if len(tr_t) == 0:
            continue
        out = ADAPTER_ROOT / f'{task}_adapter_final'
        info = train_adapter(task, tr_t, ev_t, out, epochs=C.CONFIG['qlora_epochs'])
        if info: train_infos.append(info)
        TASK_ADAPTER_DIRS[task] = out

if train_infos:
    train_summary = pd.DataFrame(train_infos)
    train_summary.to_csv(REPORT_DIR / 'qlora_training_summary.csv', index=False)
    display(train_summary)
assert (MAIN_ADAPTER / 'adapter_config.json').exists(), 'Main adapter was not saved'
if not SMOKE:
    print('contract adapter:', cc.check_adapter())

# %% id=m4b3h001 [markdown]
# ## Part B — B3: Evaluation Analysis + Multi-Adapter Routing
#
# Same 3 domain prompts (`C.DOMAIN_PROMPTS`) for **Base vs CPT vs CPT+QLoRA adapter**. All three use the chat template so the only
# difference is the weights. Plus: ROUGE-L / sentiment accuracy on the held-out instruction eval set, and a keyword/intent router that
# switches task adapters with `model.set_adapter()`.

# %% id=m4b3c001
# ===== B3-a. Base vs CPT vs QLoRA on the 3 domain prompts =====
from peft import PeftModel


def gen_many(model, prompts, **kw):
    return [chat_generate(model, tok, p, MAX_NEW, **kw)[0] for p in prompts]


m = load_model('base'); base_out = gen_many(m, C.DOMAIN_PROMPTS); del m; free_memory()
m = load_model('cpt');  cpt_out = gen_many(m, C.DOMAIN_PROMPTS);  del m; free_memory()
m = PeftModel.from_pretrained(load_model('cpt'), str(MAIN_ADAPTER))
qlora_out = gen_many(m, C.DOMAIN_PROMPTS); del m; free_memory()

compare_df = pd.DataFrame({
    'prompt': C.DOMAIN_PROMPTS, 'base_output': base_out, 'cpt_output': cpt_out, 'qlora_output': qlora_out})
for col in ['base', 'cpt', 'qlora']:
    compare_df[f'{col}_words'] = compare_df[f'{col}_output'].map(lambda t: len(t.split()))
    compare_df[f'{col}_distinct2'] = compare_df[f'{col}_output'].map(distinct_n).round(3)
compare_df['observation'] = 'TODO(team): 2-3 lines - accuracy/terminology/format differences vs. the source documents'
compare_df.to_csv(REPORT_DIR / 'domain_prompt_comparison_all_models.csv', index=False)
for r in compare_df.itertuples():
    print('=' * 100, '\nPROMPT:', r.prompt)
    print('\n[BASE ]', r.base_output[:500], '\n\n[CPT  ]', r.cpt_output[:500], '\n\n[QLoRA]', r.qlora_output[:500])

# %% id=m4b3c002
# ===== B3-b. Held-out instruction eval: CPT vs CPT+adapter (ROUGE-L, sentiment accuracy) =====
EVAL_N = 3 if SMOKE else 10            # examples per task
probe = pd.concat([g.head(EVAL_N) for _, g in eval_df_.groupby('task')]).reset_index(drop=True)
_LABEL = re.compile(r'Sentiment:\s*(Positive|Negative|Neutral)', re.I)


def score_probe(model, label):
    preds = [chat_generate(model, tok, r.instruction, 40 if SMOKE else 120)[0] for r in probe.itertuples()]
    d = probe.assign(pred=preds)
    d['rougeL'] = [rouge_l(p, r) for p, r in zip(d.pred, d.response)]
    def lab(t):
        mm = _LABEL.search(t); return mm.group(1).capitalize() if mm else None
    d['label_ok'] = [lab(p) is not None and lab(p) == lab(r) if t == 'sentiment' else np.nan
                     for p, r, t in zip(d.pred, d.response, d.task)]
    out = d.groupby('task').agg(rougeL=('rougeL', 'mean'), sentiment_acc=('label_ok', 'mean')).round(3)
    out.insert(0, 'model', label)
    return out, d


m = load_model('cpt'); res_cpt, _ = score_probe(m, 'CPT'); del m; free_memory()
m = PeftModel.from_pretrained(load_model('cpt'), str(MAIN_ADAPTER)); res_ad, det_ad = score_probe(m, 'CPT+QLoRA'); del m; free_memory()
eval_cmp = pd.concat([res_cpt, res_ad])
eval_cmp.to_csv(REPORT_DIR / 'b3_eval_rouge_sentiment.csv')
display(eval_cmp)

# %% id=m4b3c003
# ===== B3-c. Multi-adapter routing chat loop (keyword rules + intent fallback) with model.set_adapter() =====
ROUTE_RULES = [   # first match wins; order = priority
    ('sentiment',     ['sentiment', 'tone of', 'positive or negative', 'classify the tone', 'is this positive', 'is this negative']),
    ('summarization', ['summarize', 'summarise', 'summary', 'overview', 'tl;dr', 'in brief', 'key points', 'condense']),
    ('qa',            ['what', 'why', 'how', 'which', 'when', 'explain', 'define', 'list', '?']),
]


def route_query(query):
    q = query.lower()
    for adapter, kws in ROUTE_RULES:
        if any(k in q for k in kws):
            return adapter
    return 'default'


base_for_routing = load_model('cpt')
routed = PeftModel.from_pretrained(base_for_routing, str(MAIN_ADAPTER), adapter_name='default')
for t, p in TASK_ADAPTER_DIRS.items():
    if (Path(p) / 'adapter_config.json').exists():
        routed.load_adapter(str(p), adapter_name=t)
print('loaded adapters:', list(routed.peft_config.keys()))


def chat_once(query):
    name = route_query(query)
    if name not in routed.peft_config:        # e.g. task adapters not trained -> fall back
        name = 'default'
    routed.set_adapter(name)                  # <-- adapter switching
    t0 = time.perf_counter()
    resp, n = chat_generate(routed, tok, query, MAX_NEW)
    return {'query': query, 'routed_to': name, 'active_adapter': str(routed.active_adapter),
            'latency_s': round(time.perf_counter() - t0, 2), 'response': resp}


def chat_loop():
    """Interactive CLI loop (type 'exit' to stop). Not auto-run so the notebook executes end to end."""
    while True:
        q = input('You> ').strip()
        if q.lower() in {'exit', 'quit', ''}:
            break
        r = chat_once(q)
        print(f"[{r['routed_to']}] {r['response']}\n")


demo_queries = [
    'Summarize the key causes of downtime on assembly lines.',
    'How can OEE be improved with preventive maintenance?',
    'Classify the tone of this statement: Excessive injection pressure causes flash on molded parts.',
    'What is the difference between starvation and blocking?',
    'Give an overview of shift handover documentation.',
    'Tell me about machine safety culture.',
]
demo_df = pd.DataFrame([chat_once(q) for q in demo_queries])
demo_df.to_csv(REPORT_DIR / 'adapter_routing_demo.csv', index=False)
display(demo_df[['query', 'routed_to', 'active_adapter', 'latency_s']])

# routing accuracy on labelled queries
ROUTE_TEST = [
    ('Summarize this maintenance report', 'summarization'), ('Give me an overview of OEE', 'summarization'),
    ('What causes sink marks?', 'qa'), ('How do I reduce warpage?', 'qa'), ('Explain preventive maintenance', 'qa'),
    ('Is the tone of this sentence positive or negative?', 'sentiment'), ('Classify the tone of the statement', 'sentiment'),
    ('Print the schedule', 'default'), ('Hello there', 'default'),
]
acc = float(np.mean([route_query(q) == y for q, y in ROUTE_TEST]))
print(f'routing accuracy on {len(ROUTE_TEST)} labelled queries: {acc:.0%}')
pd.DataFrame([{'n_queries': len(ROUTE_TEST), 'routing_accuracy': acc}]).to_csv(REPORT_DIR / 'routing_accuracy.csv', index=False)
del routed, base_for_routing
free_memory()
# chat_loop()   # uncomment for an interactive session

# %% id=m4c0h001 [markdown]
# # Part C — Inference Optimization & Production Metrics
#
# Prompts are **fixed** across all runs (the same 3 domain prompts from B3; 10 prompts for the cost benchmark) so differences are
# attributable to inference settings only. Part C uses the **same base model loaded in Part A** (`C.CONFIG['base_model_name']`).
#
# | Run | Model | Precision |
# |---|---|---|
# | C1 decoding | base | bfloat16 |
# | C2 speculative | base + smaller draft | bfloat16 |
# | C3 quantization / cost | base | bf16 → 4-bit NF4 → 4-bit + speculative |
# | C3 production | **CPT + adapter** (adapter was trained on CPT weights) | 4-bit NF4 + speculative |

# %% id=m4c1h001 [markdown]
# ## Part C — Step 1: Decoding Strategies & Sampling
#
# Five configurations on the same 3 prompts, `max_new_tokens=150`. For each run we record the text, latency, tokens/sec, and two
# diversity/quality proxies: **distinct-2** (unique bigram ratio; higher = more diverse) and **ROUGE-L vs the greedy output**
# (lower = further from the deterministic answer). Sampling runs are seeded for reproducibility. `repetition_penalty=1.0` is fixed
# explicitly for every run because the model's own `generation_config` would otherwise add a hidden difference.

# %% id=m4c1c001
# ===== C1-a. Run all decoding strategies =====
STRATEGIES = {
    'Greedy':        dict(do_sample=False),
    'Beam Search':   dict(do_sample=False, num_beams=4, early_stopping=True),
    'Top-K':         dict(do_sample=True, top_k=50, top_p=1.0, temperature=1.0),
    'Top-P':         dict(do_sample=True, top_p=0.9, top_k=0, temperature=1.0),
    'Temp 1 (T=0.2)': dict(do_sample=True, temperature=0.2, top_k=0, top_p=1.0),
    'Temp 2 (T=0.7)': dict(do_sample=True, temperature=0.7, top_k=0, top_p=1.0),
    'Temp 3 (T=1.2)': dict(do_sample=True, temperature=1.2, top_k=0, top_p=1.0),
}


def timed_generate(model, prompt, max_new_tokens, **kw):
    if HAS_CUDA:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    text, n = chat_generate(model, tok, prompt, max_new_tokens, **kw)
    if HAS_CUDA:
        torch.cuda.synchronize()
    return text, n, time.perf_counter() - t0


free_memory()
c1_model = load_model('base')                  # same base model as Part A, bfloat16
timed_generate(c1_model, 'Warm up.', 8)        # warm-up (kernel/cache init) - not timed in results

c1_rows = []
for pi, prompt in enumerate(C.DOMAIN_PROMPTS, 1):
    for sname, kw in STRATEGIES.items():
        torch.manual_seed(C.SEED)
        text, n, dt = timed_generate(c1_model, prompt, MAX_NEW, **kw)
        c1_rows.append({'prompt_id': f'Domain Prompt {pi}', 'prompt': prompt, 'strategy': sname, 'text': text,
                        'new_tokens': n, 'latency_s': round(dt, 3), 'tok_per_s': round(n / dt, 2) if dt > 0 else float('nan')})
del c1_model
free_memory()

c1 = pd.DataFrame(c1_rows)
greedy_txt = c1[c1.strategy == 'Greedy'].set_index('prompt_id')['text']
c1['distinct2'] = c1['text'].map(distinct_n).round(3)
c1['rougeL_vs_greedy'] = [round(rouge_l(t, greedy_txt[p]), 3) for t, p in zip(c1.text, c1.prompt_id)]
c1.to_csv(REPORT_DIR / 'partc_decoding_outputs_long.csv', index=False)

# the required comparison table: Prompt x {Greedy, Beam, Top-K, Top-P, Temp1, Temp2, Temp3}
table = c1.pivot(index='prompt_id', columns='strategy', values='text')[list(STRATEGIES)]
table.to_csv(REPORT_DIR / 'partc_decoding_outputs.csv')
pd.set_option('display.max_colwidth', 180)
display(table.map(lambda t: (t[:170] + '...') if len(t) > 170 else t) if hasattr(table, 'map') else table)

# %% id=m4c1c002
# ===== C1-b. Speed + diversity summary per strategy =====
speed = (c1.groupby('strategy', sort=False)
           .agg(mean_latency_s=('latency_s', 'mean'), mean_tok_per_s=('tok_per_s', 'mean'),
                mean_distinct2=('distinct2', 'mean'), mean_rougeL_vs_greedy=('rougeL_vs_greedy', 'mean'))
           .round(3))
speed.to_csv(REPORT_DIR / 'partc_decoding_speed.csv')
display(speed)

BEST_STRATEGY = 'Greedy'     # <-- team decision after reading the table; drives C3 (factual manufacturing/SOP use case)
assert BEST_STRATEGY in STRATEGIES

# %% id=m4c1c003
# ===== C1-c. DRAFT of the ~100-word analysis (auto-filled from measured numbers; EDIT after reading real outputs) =====
g, b, tp = speed.loc['Greedy'], speed.loc['Beam Search'], speed.loc['Top-P']
t_lo, t_hi = speed.loc['Temp 1 (T=0.2)'], speed.loc['Temp 3 (T=1.2)']
analysis_c1 = (
    f"For a factual manufacturing assistant (maintenance procedures, defect causes, OEE definitions) we would deploy Greedy decoding, "
    f"or low-temperature sampling (T=0.2) when slight variation is wanted. Greedy ran at {g.mean_tok_per_s:.1f} tok/s versus "
    f"{b.mean_tok_per_s:.1f} for beam search (4 beams), and the answers are reproducible, which matters for SOP lookups. "
    f"Top-P (distinct-2 {tp.mean_distinct2:.2f}) and high temperature T=1.2 (distinct-2 {t_hi.mean_distinct2:.2f}, ROUGE-L vs greedy "
    f"{t_hi.mean_rougeL_vs_greedy:.2f}) diverge from the deterministic answer, increasing the risk of wrong parameters. "
    f"Use Top-P only for open-ended explanations."
)
print(f'DRAFT analysis ({len(analysis_c1.split())} words) - verify against the table before submitting:\n')
print(analysis_c1)
(REPORT_DIR / 'partc_c1_analysis.txt').write_text(analysis_c1, encoding='utf-8')

# %% id=m4c2h001 [markdown]
# ## Part C — Step 2: Speculative Decoding
#
# A small **draft** model proposes several tokens; the large **target** model verifies them in one forward pass (Hugging Face
# *assisted generation*: `generate(..., assistant_model=draft)`). With greedy decoding the output must equal the target-only output
# (lossless), so any quality difference would indicate numerical noise only. Requirements: same tokenizer/vocabulary, smaller than the
# target, both resident in VRAM at once. Default pair: **Qwen2.5-1.5B-Instruct (target) + Qwen2.5-0.5B-Instruct (draft)**.
# Benchmark = the same 3 prompts as C1, `max_new_tokens=150`, greedy.

# %% id=m4c2c001
# ===== C2. Speculative decoding benchmark =====
DRAFT_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load_draft(target):
    if SMOKE:                                   # tiny random draft with the same vocab (wiring test only)
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cfg = Qwen2Config(vocab_size=target.config.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024, tie_word_embeddings=True)
        d = Qwen2ForCausalLM(cfg).to(target.device).eval()
    else:
        from transformers import AutoModelForCausalLM
        d = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL, torch_dtype=torch.bfloat16 if HAS_CUDA else torch.float32,
                                                 device_map='auto' if HAS_CUDA else None)
        d.eval()
    assert d.config.vocab_size == target.config.vocab_size, 'draft/target vocab mismatch'
    assert n_params(d) < n_params(target), 'draft must be smaller than target'
    return d


free_memory()
if HAS_CUDA:
    torch.cuda.reset_peak_memory_stats()
target = load_model('base')
draft = load_draft(target)
if HAS_CUDA:
    print(f'target + draft resident together: peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB')
print(f'params: target {n_params(target) / 1e6:.1f}M, draft {n_params(draft) / 1e6:.1f}M')

timed_generate(target, 'Warm up.', 8)
timed_generate(target, 'Warm up.', 8, assistant_model=draft)
c2_rows = []
for pi, prompt in enumerate(C.DOMAIN_PROMPTS, 1):
    t_txt, t_n, t_dt = timed_generate(target, prompt, MAX_NEW)                              # target only (greedy)
    s_txt, s_n, s_dt = timed_generate(target, prompt, MAX_NEW, assistant_model=draft)       # speculative (greedy)
    c2_rows.append({'prompt_id': f'Domain Prompt {pi}', 'baseline_latency_s': round(t_dt, 3), 'spec_latency_s': round(s_dt, 3),
                    'baseline_tok_per_s': round(t_n / t_dt, 2), 'spec_tok_per_s': round(s_n / s_dt, 2),
                    'speedup_x': round(t_dt / s_dt, 2), 'identical_output': t_txt == s_txt,
                    'rougeL_spec_vs_baseline': round(rouge_l(s_txt, t_txt), 3)})
del target, draft
free_memory()
c2 = pd.DataFrame(c2_rows)
c2.loc['mean'] = c2.drop(columns=['prompt_id']).mean(numeric_only=True)
c2.to_csv(REPORT_DIR / 'partc_speculative_benchmark.csv')
display(c2)
print('Observation guide: speed-up depends on the draft acceptance rate. Greedy speculative output should be identical to the baseline; '
      'if identical_output is False, differences come from numerical effects in bf16 (verify with ROUGE-L), not from a different algorithm.')

# %% id=m4c3h001 [markdown]
# ## Part C — Step 3: 4-bit Quantization & Production Cost
#
# 4-bit NF4 via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)`.
# Benchmark: **10 domain prompts**, best decoding strategy from C1 (`BEST_STRATEGY`), batch size 1, `max_new_tokens=150`; record
# peak VRAM (including weights) and aggregate throughput (total generated tokens / total time).
#
# $$\text{Cost per 1M tokens} = \frac{1{,}000{,}000}{\text{throughput (tok/s)}} \div 3600 \times \text{hourly rate}$$
#
# Hourly rates: **T4 = ₹3.50/hr, A100 = ₹12.00/hr** (both reported). We also report **ROUGE-L against reference answers** on held-out
# QA pairs as a quality proxy, so the quantization/speculative trade-off is visible rather than assumed.
#
# **Final production configuration:** the *fine-tuned adapter* on top of the **4-bit CPT model + speculative decoding**. The adapter
# was trained on the CPT weights, so it is loaded on the 4-bit **CPT** checkpoint (loading it on the original base would mismatch the
# weights it was trained against). Compare its quality/throughput/cost with the base-model rows to see the combined effect of CPT +
# adapter, not only of the inference technique.

# %% id=m4c3c001
# ===== C3-a. Benchmark harness =====
BENCH_PROMPTS = list(C.DOMAIN_PROMPTS) + [
    'What is the difference between preventive and predictive maintenance?',
    'How do you calculate availability, performance and quality in OEE?',
    'Why does warpage occur in molded plastic parts and how can it be reduced?',
    'List the main elements of a shift handover note on a production line.',
    'What causes short shots in injection molding?',
    'How does line balancing reduce idle time on an assembly line?',
    'Explain the five whys technique for root cause analysis of downtime.',
]
assert len(BENCH_PROMPTS) == 10
HOURLY_RATE_INR = {'T4': 3.50, 'A100': 12.00}
BEST_KW = dict(STRATEGIES[BEST_STRATEGY])
_ev = pd.read_json(EVAL_JSONL, lines=True)
probe_qa = (_ev[_ev.task == 'qa'] if (_ev.task == 'qa').any() else _ev).head(3 if SMOKE else 10)


def cost_per_million_tokens(tok_per_s, hourly_rate):
    return (1_000_000 / tok_per_s) / 3600 * hourly_rate if tok_per_s and tok_per_s > 0 else float('nan')


def run_config(name, loader, with_draft=False, note=''):
    free_memory()
    if HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()
    model = loader()
    draft = load_draft(model) if with_draft else None
    kw = dict(BEST_KW)
    if draft is not None:
        if kw.get('num_beams', 1) > 1:       # assisted generation does not support beam search
            kw = dict(STRATEGIES['Greedy']); note += ' (spec uses greedy: beam unsupported)'
        kw['assistant_model'] = draft
    timed_generate(model, 'Warm up.', 8, **kw)
    tokens, secs = 0, 0.0
    for p in BENCH_PROMPTS:
        torch.manual_seed(C.SEED)
        _, n, dt = timed_generate(model, p, MAX_NEW, **kw)
        tokens += n; secs += dt
    peak = torch.cuda.max_memory_allocated() / 1024**3 if HAS_CUDA else float('nan')
    tps = tokens / secs if secs > 0 else float('nan')
    q = [rouge_l(chat_generate(model, tok, r.instruction, MAX_NEW, **kw)[0], r.response) for r in probe_qa.itertuples()]
    row = {'configuration': name, 'peak_vram_gb': round(peak, 2), 'throughput_tok_s': round(tps, 2),
           'mean_latency_s_per_prompt': round(secs / len(BENCH_PROMPTS), 3),
           'cost_per_1M_inr_T4': round(cost_per_million_tokens(tps, HOURLY_RATE_INR['T4']), 2),
           'cost_per_1M_inr_A100': round(cost_per_million_tokens(tps, HOURLY_RATE_INR['A100']), 2),
           'rougeL_vs_reference': round(float(np.mean(q)), 3), 'status': 'ok' + note}
    del model, draft
    free_memory()
    return row


def skipped(name, why):
    return {'configuration': name, 'peak_vram_gb': float('nan'), 'throughput_tok_s': float('nan'),
            'mean_latency_s_per_prompt': float('nan'), 'cost_per_1M_inr_T4': float('nan'), 'cost_per_1M_inr_A100': float('nan'),
            'rougeL_vs_reference': float('nan'), 'status': f'SKIPPED: {why}'}


# 4-bit needs CUDA + bitsandbytes. In SMOKE mode a full-precision stand-in exercises the same code path (clearly labelled).
Q_OK = USE_4BIT or SMOKE
Q_NOTE = '' if USE_4BIT else ' (SMOKE stand-in: NOT 4-bit)'
WHY = 'needs CUDA + bitsandbytes'

# %% id=m4c3c002
# ===== C3-b. Run the three required configurations =====
results = []
results.append(run_config('bfloat16 (Part A baseline)', lambda: load_model('base')))
results.append(run_config('4-bit NF4 quantized', lambda: load_model('base', quant=USE_4BIT), note=Q_NOTE) if Q_OK
               else skipped('4-bit NF4 quantized', WHY))
results.append(run_config('4-bit + Speculative Decoding', lambda: load_model('base', quant=USE_4BIT), with_draft=True, note=Q_NOTE) if Q_OK
               else skipped('4-bit + Speculative Decoding', WHY))
cost_df = pd.DataFrame(results)
cost_df.to_csv(REPORT_DIR / 'partc_cost_benchmark.csv', index=False)
display(cost_df)

# %% id=m4c3c003
# ===== C3-c. Production configuration: fine-tuned adapter + 4-bit + speculative decoding =====
def load_adapter_4bit():
    return PeftModel.from_pretrained(load_model('cpt', quant=USE_4BIT), str(MAIN_ADAPTER))


prod = (run_config('Adapter + 4-bit + Speculative (production)', load_adapter_4bit, with_draft=True, note=Q_NOTE) if Q_OK
        else skipped('Adapter + 4-bit + Speculative (production)', WHY))
prod_df = pd.DataFrame([prod])

ref = cost_df[cost_df.configuration == '4-bit + Speculative Decoding'].iloc[0]
for col, nm in [('throughput_tok_s', 'throughput_change_pct'), ('cost_per_1M_inr_T4', 'cost_T4_change_pct'),
                ('cost_per_1M_inr_A100', 'cost_A100_change_pct')]:
    prod_df[nm] = round((prod_df[col] - ref[col]) / ref[col] * 100, 1) if pd.notna(ref[col]) else float('nan')
prod_df['rougeL_change_abs'] = round(prod_df['rougeL_vs_reference'] - ref['rougeL_vs_reference'], 3)
prod_df.to_csv(REPORT_DIR / 'partc_adapter_quant_speculative.csv', index=False)
display(prod_df.T)

pd.concat([cost_df, prod_df[cost_df.columns]]).to_csv(REPORT_DIR / 'partc_all_configs.csv', index=False)
print('Compared with "4-bit + Speculative (base)": positive rougeL_change_abs = the adapter+CPT answers match the domain references better.')

# %% id=m4done001
# ===== Self-check: all Member-4 artifacts exist =====
expected = ['instruction_split_stats.csv', 'qlora_training_summary.csv', 'domain_prompt_comparison_all_models.csv',
            'b3_eval_rouge_sentiment.csv', 'adapter_routing_demo.csv', 'partc_decoding_outputs.csv', 'partc_decoding_speed.csv',
            'partc_speculative_benchmark.csv', 'partc_cost_benchmark.csv', 'partc_adapter_quant_speculative.csv']
missing = [f for f in expected if not (REPORT_DIR / f).exists()]
print('MISSING reports:', missing if missing else 'none')
