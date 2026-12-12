# %% id=a62d241c [markdown]
# ## Part A — Step 4: CPT Training Loop & Loss Analysis

# %% id=34d1ca40
# ===== 9. Build dataset and trainer with loss callback =====
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, TrainerCallback, DataCollatorForLanguageModeling

class PackedTokenDataset(Dataset):
    def __init__(self, parquet_path: Path):
        self.df = pd.read_parquet(parquet_path)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        ids = self.df.iloc[idx]['input_ids']
        x = torch.tensor(ids, dtype=torch.long)
        return {'input_ids': x, 'labels': x.clone()}

class LossLoggerCallback(TrainerCallback):
    def __init__(self):
        self.logs = []
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and 'loss' in logs:
            self.logs.append({'step': state.global_step, 'loss': logs['loss']})

dataset = PackedTokenDataset(PACKED_DIR / 'packed_sequences.parquet')

# Train/eval split (for training monitoring only; main eval is Step 5)
n = len(dataset)
n_eval = max(1, int(CONFIG['eval_split_ratio'] * n))
n_train = n - n_eval
train_subset, eval_subset = torch.utils.data.random_split(dataset, [n_train, n_eval], generator=torch.Generator().manual_seed(SEED))

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

loss_cb = LossLoggerCallback()

args = TrainingArguments(
    output_dir=str(ARTIFACTS_DIR / 'cpt_model'),
    per_device_train_batch_size=CONFIG['per_device_train_batch_size'],
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
    learning_rate=CONFIG['cpt_learning_rate'],
    warmup_ratio=CONFIG['cpt_warmup_ratio'],
    max_steps=CONFIG['max_cpt_steps'],
    logging_steps=CONFIG['logging_steps'],
    save_steps=CONFIG['save_steps'],
    eval_strategy='steps',
    eval_steps=CONFIG['logging_steps'] * 5,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
    gradient_checkpointing=True,
    report_to=[],
    save_total_limit=2,
)

trainer = Trainer(
    model=base_model,
    args=args,
    train_dataset=train_subset,
    eval_dataset=eval_subset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    callbacks=[loss_cb],
)

print('Trainer ready. Run trainer.train() in next cell.')

# %% id=cc491398
# ===== 10. Run CPT training =====
train_result = trainer.train()
print(train_result)

# Save final CPT model & tokenizer
cpt_dir = ARTIFACTS_DIR / 'cpt_model_final'
trainer.model.save_pretrained(cpt_dir)
tokenizer.save_pretrained(cpt_dir)
print('Saved CPT model to:', cpt_dir.resolve())

# %% id=841ca46c
# ===== 11. Plot loss curve and identify plateau =====
loss_df = pd.DataFrame(loss_cb.logs)
loss_df.to_csv(REPORTS_DIR / 'cpt_loss_logs.csv', index=False)

plt.figure(figsize=(8, 4))
plt.plot(loss_df['step'], loss_df['loss'])
plt.title('CPT Training Loss vs Step')
plt.xlabel('Training Step')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

if len(loss_df) >= 10:
    rolling = loss_df['loss'].rolling(5).mean()
    slope = rolling.diff()
    plateau_idx = slope.abs().idxmin() if slope.notna().any() else None
    if plateau_idx is not None:
        print('Approx plateau step:', int(loss_df.loc[plateau_idx, 'step']))
else:
    print('Not enough points to estimate plateau robustly.')

# %% id=099c0941 [markdown]
# ## Part A — Step 5A: Evaluation (Domain Perplexity)

# %% id=9a84f989
# ===== 12. Perplexity evaluation loop: base vs CPT =====
from transformers import AutoModelForCausalLM

def compute_perplexity(model, token_sequences: List[List[int]], device: str = None) -> float:
    model.eval()
    losses = []
    dev = device or (model.device if hasattr(model, 'device') else ('cuda' if torch.cuda.is_available() else 'cpu'))
    for ids in token_sequences:
        x = torch.tensor([ids], dtype=torch.long).to(dev)
        with torch.no_grad():
            out = model(input_ids=x, labels=x)
            losses.append(out.loss.item())
    mean_loss = float(np.mean(losses)) if losses else float('inf')
    ppl = float(math.exp(mean_loss)) if np.isfinite(mean_loss) else float('inf')
    return ppl

packed_eval = [eval_subset[i]['input_ids'].tolist() for i in range(len(eval_subset))]

base_eval_model = AutoModelForCausalLM.from_pretrained(
    CONFIG['base_model_name'],
    torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
    device_map='auto' if torch.cuda.is_available() else None,
    trust_remote_code=True
)
cpt_eval_model = AutoModelForCausalLM.from_pretrained(
    str(ARTIFACTS_DIR / 'cpt_model_final'),
    torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
    device_map='auto' if torch.cuda.is_available() else None,
    trust_remote_code=True
)

base_ppl = compute_perplexity(base_eval_model, packed_eval)
cpt_ppl = compute_perplexity(cpt_eval_model, packed_eval)
ppl_drop_pct = ((base_ppl - cpt_ppl) / base_ppl * 100.0) if base_ppl > 0 else 0.0

ppl_df = pd.DataFrame([{
    'base_model_ppl': base_ppl,
    'cpt_model_ppl': cpt_ppl,
    'ppl_reduction_percent': ppl_drop_pct
}])
ppl_df.to_csv(REPORTS_DIR / 'perplexity_comparison.csv', index=False)
display(ppl_df)

# %% id=7ae0b50f [markdown]
# ## Part A — Step 5B: Catastrophic Forgetting Check

# %% id=72747af2
# ===== 13. General-domain prompt retention check =====
general_prompts = [
    'The capital of France is...',
    'Water boils at...',
    'The speed of light is approximately...'
]

rows = []
for gp in general_prompts:
    base_out = generate_text(base_eval_model, tokenizer, gp, max_new_tokens=60)
    cpt_out = generate_text(cpt_eval_model, tokenizer, gp, max_new_tokens=60)
    verdict = 'Retained'  # manual update after review
    rows.append({
        'prompt': gp,
        'base_output': base_out,
        'cpt_output': cpt_out,
        'verdict': verdict
    })

forget_df = pd.DataFrame(rows)
forget_df.to_csv(REPORTS_DIR / 'catastrophic_forgetting_check.csv', index=False)
display(forget_df)
