# %% id=f4fa9dbf [markdown]
# ## Part A — Step 2: Tokenization & Packed Dataset

# %% id=21b8f23a
# ===== 5. Load tokenizer and tokenize docs with BOS/EOS =====
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(CONFIG['base_model_name'], trust_remote_code=True)
if tokenizer.pad_token is None and tokenizer.eos_token is not None:
    tokenizer.pad_token = tokenizer.eos_token

clean_files = sorted(PROCESSED_TXT_DIR.glob('*.txt'))
docs = [p.read_text(encoding='utf-8', errors='ignore') for p in clean_files]

all_doc_token_ids = []
doc_token_lens = []

for d in docs:
    ids = tokenizer.encode(d, add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id] + ids
    if tokenizer.eos_token_id is not None:
        ids = ids + [tokenizer.eos_token_id]
    all_doc_token_ids.append(ids)
    doc_token_lens.append(len(ids))

total_tokens = int(sum(doc_token_lens))
avg_doc_tokens = float(np.mean(doc_token_lens)) if doc_token_lens else 0.0

print('Documents:', len(all_doc_token_ids))
print('Total tokens:', total_tokens)
print('Average doc length (tokens):', round(avg_doc_tokens, 2))

# %% id=4d0998c3
# ===== 6. Sequence packing and save parquet =====
flat_ids = []
for ids in all_doc_token_ids:
    flat_ids.extend(ids)

max_len = CONFIG['max_seq_len']
n_full = len(flat_ids) // max_len
packed = []
for i in range(n_full):
    start = i * max_len
    end = start + max_len
    packed.append(flat_ids[start:end])

packed_df = pd.DataFrame({'input_ids': packed})
packed_path = PACKED_DIR / 'packed_sequences.parquet'
packed_df.to_parquet(packed_path, index=False)

token_stats = pd.DataFrame([{
    'total_tokens': total_tokens,
    'avg_doc_tokens': avg_doc_tokens,
    'num_packed_sequences': len(packed),
    'max_seq_len': max_len
}])
token_stats.to_csv(REPORTS_DIR / 'token_stats.csv', index=False)
display(token_stats)

# %% id=9f6df65d [markdown]
# ## Part A — Step 3: Model Loading & Architecture Inspection

# %% id=cc9db3f9
# ===== 7. Load base model and inspect architecture =====
import torch
from transformers import AutoModelForCausalLM

dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

base_model = AutoModelForCausalLM.from_pretrained(
    CONFIG['base_model_name'],
    torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
    device_map='auto' if torch.cuda.is_available() else None,
    trust_remote_code=True
)
base_model.gradient_checkpointing_enable()

cfg = base_model.config
num_layers = getattr(cfg, 'num_hidden_layers', None)
num_heads = getattr(cfg, 'num_attention_heads', None)
hidden_size = getattr(cfg, 'hidden_size', None)
head_dim = (hidden_size // num_heads) if (hidden_size and num_heads) else None
vocab_size = getattr(cfg, 'vocab_size', None)

total_params = sum(p.numel() for p in base_model.parameters())
trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)

lm_head_out = getattr(base_model.lm_head, 'out_features', None) if hasattr(base_model, 'lm_head') else None
lm_head_check = (lm_head_out == vocab_size) if (lm_head_out is not None and vocab_size is not None) else False

arch_df = pd.DataFrame([{
    'model_name': CONFIG['base_model_name'],
    'total_params': int(total_params),
    'trainable_params': int(trainable_params),
    'num_decoder_layers': num_layers,
    'num_attention_heads': num_heads,
    'hidden_size': hidden_size,
    'head_dimension': head_dim,
    'vocab_size': vocab_size,
    'lm_head_out_features': lm_head_out,
    'lm_head_matches_vocab': lm_head_check,
}])
arch_df.to_csv(REPORTS_DIR / 'architecture_audit.csv', index=False)
display(arch_df)

# %% id=bfaec956
# ===== 8. Baseline inference on 3 domain prompts =====
def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 120) -> str:
    model.eval()
    inputs = tokenizer(prompt, return_tensors='pt')
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0], skip_special_tokens=True)

domain_prompts = [
    'Explain preventive maintenance strategy for CNC machines in a factory.',
    'What are key causes of defects in injection molding and how to reduce them?',
    'How does Overall Equipment Effectiveness (OEE) help manufacturing operations?'
]

baseline_rows = []
for p in domain_prompts:
    txt = generate_text(base_model, tokenizer, p)
    baseline_rows.append({'prompt': p, 'base_output': txt})

baseline_df = pd.DataFrame(baseline_rows)
baseline_df.to_csv(REPORTS_DIR / 'baseline_domain_outputs.csv', index=False)
display(baseline_df)
