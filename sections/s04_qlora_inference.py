# %% id=48ab4241 [markdown]
# ## Part B — B1: Instruction Dataset Creation (Fully Local)

# %% id=59fa5fcc
# ===== 14. Local synthetic instruction generation =====
def chunk_text(text: str, max_chars: int = 2500) -> List[str]:
    text = text.strip()
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

def build_generation_prompt(chunk: str) -> str:
    return (
        'Read the text below and generate 8 instruction-response pairs in JSON list format. '
        'Use ONLY facts from the text. Each item must have keys: instruction, response.\n\n'
        f'TEXT:\n{chunk}'
    )

def parse_json_list(text: str) -> List[Dict[str, str]]:
    # naive parser fallback
    try:
        start = text.find('[')
        end = text.rfind(']')
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end+1])
    except Exception:
        return []
    return []

clean_docs = [p.read_text(encoding='utf-8', errors='ignore') for p in sorted(PROCESSED_TXT_DIR.glob('*.txt'))]

instruction_rows = []
for doc in clean_docs:
    for ch in chunk_text(doc):
        prompt = build_generation_prompt(ch)
        gen = generate_text(cpt_eval_model, tokenizer, prompt, max_new_tokens=400)
        pairs = parse_json_list(gen)
        for x in pairs:
            inst = (x.get('instruction') or '').strip()
            resp = (x.get('response') or '').strip()
            if len(inst) > 10 and len(resp) > 20:
                instruction_rows.append({'instruction': inst, 'response': resp})

instr_df = pd.DataFrame(instruction_rows).drop_duplicates()
instr_df = instr_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

n_total = len(instr_df)
n_eval = int(CONFIG['instruction_split_ratio'] * n_total)
eval_df = instr_df.iloc[:n_eval].copy()
train_df = instr_df.iloc[n_eval:].copy()

train_path = INSTR_DIR / 'instructions_train.jsonl'
eval_path = INSTR_DIR / 'instructions_eval.jsonl'

train_df.to_json(train_path, orient='records', lines=True, force_ascii=False)
eval_df.to_json(eval_path, orient='records', lines=True, force_ascii=False)

split_stats = pd.DataFrame([{
    'total_pairs': n_total,
    'train_pairs': len(train_df),
    'eval_pairs': len(eval_df)
}])
split_stats.to_csv(REPORTS_DIR / 'instruction_split_stats.csv', index=False)
display(split_stats)

# %% id=9104a9d1 [markdown]
# ## Part B — B2: QLoRA Fine-Tuning (Balanced Adapter Defaults)

# %% id=8b952113
# ===== 15. QLoRA setup and SFT =====
# Sensible defaults (Balanced Adapter):
# r=16, alpha=32, dropout=0.05, target_modules=[q_proj, k_proj, v_proj, o_proj]

from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
)

qlora_model = AutoModelForCausalLM.from_pretrained(
    str(ARTIFACTS_DIR / 'cpt_model_final'),
    quantization_config=bnb_config,
    device_map='auto' if torch.cuda.is_available() else None,
    trust_remote_code=True
)
qlora_model.gradient_checkpointing_enable()

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']
)

train_data = load_dataset('json', data_files=str(INSTR_DIR / 'instructions_train.jsonl'))['train']
eval_data = load_dataset('json', data_files=str(INSTR_DIR / 'instructions_eval.jsonl'))['train']

def to_sft_text(ex):
    # simple instruction format (replace with model-specific chat template if needed)
    return {'text': f"Instruction: {ex['instruction']}\nResponse: {ex['response']}"}

train_data = train_data.map(to_sft_text)
eval_data = eval_data.map(to_sft_text)

sft_args = TrainingArguments(
    output_dir=str(ARTIFACTS_DIR / 'adapters' / 'balanced_adapter'),
    num_train_epochs=CONFIG['qlora_epochs'],
    per_device_train_batch_size=CONFIG['qlora_batch_size'],
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=CONFIG['qlora_grad_accum'],
    learning_rate=CONFIG['qlora_learning_rate'],
    logging_steps=10,
    eval_strategy='steps',
    eval_steps=50,
    save_steps=100,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
    report_to=[]
)

sft_trainer = SFTTrainer(
    model=qlora_model,
    tokenizer=tokenizer,
    train_dataset=train_data,
    eval_dataset=eval_data,
    peft_config=peft_config,
    args=sft_args,
    dataset_text_field='text',
    max_seq_length=CONFIG['max_seq_len']
)

print('SFT trainer ready. Run sft_trainer.train() in next cell.')

# %% id=795de3ae
# ===== 16. Run QLoRA SFT and save adapter =====
sft_result = sft_trainer.train()
print(sft_result)

adapter_dir = ARTIFACTS_DIR / 'adapters' / 'balanced_adapter_final'
sft_trainer.model.save_pretrained(adapter_dir)
print('Saved adapter to:', adapter_dir.resolve())

# %% id=b239207b [markdown]
# ## Part B — B3: Evaluation Analysis + Adapter Routing Chat Loop

# %% id=81a74336
# ===== 17. Compare outputs: Base vs CPT vs QLoRA =====
try:
    qlora_infer_model = sft_trainer.model
except NameError:
    qlora_infer_model = qlora_model

rows = []
for p in domain_prompts:
    b = generate_text(base_eval_model, tokenizer, p)
    c = generate_text(cpt_eval_model, tokenizer, p)
    q = generate_text(qlora_infer_model, tokenizer, p)
    rows.append({
        'prompt': p,
        'base_output': b,
        'cpt_output': c,
        'qlora_output': q,
        'observation': 'Fill brief qualitative observation'
    })

compare_df = pd.DataFrame(rows)
compare_df.to_csv(REPORTS_DIR / 'domain_prompt_comparison_all_models.csv', index=False)
display(compare_df)

# %% id=0af0e262
# ===== 18. Simple adapter routing chat loop =====
# If multiple adapters are trained, call model.set_adapter('<name>') accordingly.

def route_query(query: str) -> str:
    q = query.lower()
    if any(k in q for k in ['summarize', 'summary', 'overview']):
        return 'summarization'
    if any(k in q for k in ['why', 'how', 'what', 'explain']):
        return 'qa'
    return 'default'

def chat_once(query: str) -> Dict[str, str]:
    route = route_query(query)
    # Example if multiple adapters available:
    # if route == 'summarization': model.set_adapter('sum_adapter')
    # elif route == 'qa': model.set_adapter('qa_adapter')
    # else: model.set_adapter('default_adapter')

    response = generate_text(qlora_infer_model, tokenizer, query, max_new_tokens=120)
    return {'route': route, 'query': query, 'response': response}

# Demo
demo_queries = [
    'Summarize key causes of downtime in assembly lines.',
    'How can OEE be improved with maintenance planning?',
    'Give best practices for shift handover documentation.'
]

demo_rows = [chat_once(q) for q in demo_queries]
demo_df = pd.DataFrame(demo_rows)
demo_df.to_csv(REPORTS_DIR / 'adapter_routing_demo.csv', index=False)
display(demo_df)
