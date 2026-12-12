# Building & Fine-Tuning a Domain-Specific LLM
## End-to-End Pipeline: Continual Pre-Training (CPT) + QLoRA Instruction Fine-Tuning

**Team Size:** 4  
**Execution:** University Server / Google Colab  
**Target Configuration:** RAM 1–16 GB, CPU 0.5–4 cores, Storage 5–10 GB, GPU RTX6000  
**Notebook Requirement:** Single `.ipynb` file (all steps integrated)  
**Model Policy:** Open-source only, fully local pipeline (no external API calls)  
**Candidate Domains:** Finance or Manufacturing

---

## 1) Domain Selection Recommendation

### Recommended domain: **Manufacturing** (Primary)
**Why better under your constraints:**
- Easier to collect open PDFs (manuals, standards summaries, maintenance docs, whitepapers).
- Lower legal/privacy risk compared with finance reports containing restrictive content.
- Instruction generation quality is often clearer (procedures, troubleshooting, safety SOPs).

### Alternate domain: **Finance** (Secondary)
Use if your faculty prefers finance strongly.  
Caution: ensure all data is public and redistributable.

---

## 2) Model Selection for RTX6000 + Limited RAM/Storage

Given **RTX6000 GPU** with **limited system RAM (1–16 GB)** and **storage cap (5–10 GB)**, use a model size that balances quality and footprint.

### Primary model (recommended)
- **`Qwen/Qwen2.5-1.5B-Instruct`** (or base non-instruct variant for CPT if available)
- Rationale:
   - Strong quality jump over 0.5B while still practical with QLoRA and memory controls.
   - Strong tokenizer and robust instruction behavior.
   - Compatible with 4-bit quantization for efficient fine-tuning and inference.

### Backup options
1. **`Qwen/Qwen2.5-0.5B-Instruct`** (safe fallback for very low RAM sessions)
2. **`TinyLlama/TinyLlama-1.1B-Chat-v1.0`** (lightweight alternative)
3. **`Qwen/Qwen2.5-3B-Instruct`** (only if RAM/VRAM headroom and runtime are stable)

### Precision + memory strategy
- **CPT:** bf16 preferred on RTX6000; fallback fp16 when needed.
- **QLoRA:** 4-bit quantization (`bitsandbytes`) + gradient checkpointing + micro-batch size 1 + gradient accumulation.
- **Sequence length policy:** start at 512; increase to 1024 only if memory remains stable.
- **Storage policy (5–10 GB):** keep only final/best checkpoints (`save_total_limit=1 or 2`), compress intermediate artifacts, and cap raw corpus size for first run.

### Practical resource presets
- **Low preset (RAM 1–4 GB / 0.5–2 cores):** model 0.5B–1.1B, seq_len 256–512, max_steps 300–600.
- **Medium preset (RAM 8–16 GB / 2–4 cores):** model 1.5B, seq_len 512–1024, max_steps 600–1500.

---

## 3) Single-Notebook Architecture (Required)

Create one notebook:  
`domain_llm_cpt_qlora_pipeline.ipynb`

### Notebook Section Plan

1. **Title, Objectives, Team Info, Reproducibility Seed**
2. **Environment Setup & Dependency Check**
3. **Domain + Model Choice Justification**
4. **Part A Step 1: PDF Collection, Extraction, Cleaning**
5. **Part A Step 2: Tokenization + BOS/EOS + Packing + Parquet**
6. **Part A Step 3: Model Loading + Architecture Audit + Baseline Inference**
7. **Part A Step 4: CPT Training + Loss Callback + Loss Curve + Checkpoint Save**
8. **Part A Step 5A: Domain Perplexity (Base vs CPT)**
9. **Part A Step 5B: Catastrophic Forgetting Check (General prompts table)**
10. **Part B1: Instruction Dataset Creation (local synthetic generation)**
11. **Part B2: QLoRA SFT (single adapter config)**
12. **Part B3: Domain Evaluation + Adapter-based Routing Chat Loop**
13. **Final Comparison Tables, Key Findings, Limitations, Next Steps**

---

## 4) Part A Detailed Implementation Plan

## Step 1 — Data Collection, Extraction, Cleaning

### Inputs
- Folder of domain PDFs (`/data/raw_pdfs`)

### Processing pipeline
1. Extract page-wise text to `.txt` per PDF.
2. Cleaning filters:
   - Length filter (min characters or min tokens).
   - Deduplication (exact + near-duplicate hash).
   - Language filter (English only; local detector).

### Required outputs
- `data/processed_txt/*.txt`
- `reports/cleaning_stats.csv`
- Table with counts before/after each filter.
- Brief note: identify highest-impact cleaning step.

### Suggested local libraries
- `pymupdf` or `pypdf`
- `langdetect` or `fasttext` (local model file)

---

## Step 2 — Tokenization & Packed Dataset

### Rules
- Use **same tokenizer as model** everywhere.
- Add BOS and EOS for each document.
- Concatenate all token ids; chunk into fixed length (e.g., 512).
- Save packed sequences as Parquet.

### Required metrics
- Total token count
- Avg document length (tokens)
- Number of packed sequences

---

## Step 3 — Model Loading & Architecture Inspection

Load with `AutoModelForCausalLM.from_pretrained()`.

Report:
- Total trainable parameters
- Decoder layers
- Attention heads
- Hidden size
- Head dimension
- `lm_head.out_features == vocab_size` check (pass/fail)
- Baseline outputs for 3 domain prompts (pre-CPT)

---

## Step 4 — CPT Training Loop & Loss Analysis

### Training defaults (memory-safe)
- Learning rate: `2e-5` (start conservative)
- Warmup ratio: `0.05`
- Batch size: `1`
- Gradient accumulation: `4` to `16` (increase only if needed for stability)
- Max steps: pilot (e.g., 300–600), then scale (e.g., 600–1500)
- Gradient checkpointing: enabled
- Save limit: `save_total_limit=1` or `2` to respect storage limits

### Required outputs
- Custom callback log of loss per logging step
- Loss curve plot (step vs loss)
- Plateau observation (where flattening begins)
- Save checkpoint + tokenizer for Part B

---

## Step 5A — Domain Perplexity

Use 10% held-out domain set never used in CPT.

Report:
- Base model PPL
- CPT model PPL
- PPL reduction %

Expected successful range: ~10–40% reduction (dataset/steps dependent).

---

## Step 5B — Catastrophic Forgetting

Evaluate base vs CPT on 3 general prompts:
- “The capital of France is…”
- “Water boils at…”
- “The speed of light is approximately…”

Output format:
- Side-by-side table: prompt | base output | CPT output | verdict (Retained/Degraded)

---

## 5) Part B Detailed Implementation Plan

## B1 — Instruction Dataset Creation (Fully Local)

Source: cleaned `.txt` from Part A.

### Method (local synthetic generation)
- Use local base/CPT model itself (or small local generator model) to create Q/A pairs.
- Prompt template (local):
  - “Read the text below and generate 8–10 instruction-response pairs in JSON.
     Use ONLY facts from the text.
     Return list items with keys: instruction, response.”

### Split
- 80% train / 20% eval
- Save:
  - `data/instructions_train.jsonl`
  - `data/instructions_eval.jsonl`
- Report counts.

### Dataset sizing guidance (for RAM/storage limits)
- Start with a compact first run (e.g., 100–500 cleaned docs or a token-capped subset).
- Expand corpus only after a successful dry run and checkpoint validation.

---

## B2 — QLoRA Fine-Tuning (Single Adapter Configuration)

Use `transformers + peft + bitsandbytes + trl(SFTTrainer)`.

### Sensible default adapter config (Balanced)
- `r = 16`
- `lora_alpha = 32`
- `lora_dropout = 0.05`
- `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]`
- `bias = "none"`
- `task_type = "CAUSAL_LM"`

### Why this config
- Better quality than very low-rank adapters.
- Still memory-feasible in low VRAM with 4-bit loading.
- Stable baseline for student projects.

---

## B3 — Evaluation + Adapter Routing Chat Loop

### Evaluate on same 3 domain prompts
Provide:
- Base response
- CPT response
- QLoRA response
- Short qualitative observation

### Chat loop requirement
Implement a CLI/notebook loop with simple routing:
- If query contains “summarize/overview” → summarization adapter
- If query contains “why/how/what is” → QA adapter
- Else → default adapter

Use:
- `model.set_adapter("adapter_name")`

(If training multiple adapters is too heavy, simulate routing with one trained + one fallback adapter and clearly document.)

---

## 6) Best Evaluation Metrics (Recommended)

Minimum required + best-practice extras:

1. **Perplexity (required)**  
   - Domain held-out set, Base vs CPT.

2. **Instruction-following quality (recommended)**  
   - Exact match / ROUGE-L / BERTScore on eval instruction set (if references are available).

3. **Faithfulness / groundedness (recommended for synthetic data)**  
   - % responses with statements supported by source chunk (manual audit sample of 30–50).

4. **Catastrophic forgetting check (required qualitative)**  
   - General prompt retention verdict table.

5. **Efficiency metrics (recommended)**
   - Tokens/sec (train/infer), GPU memory peak, training time per 100 steps.

---

## 7) Team Task Assignment Plan (4 Members)

## Member 1 — Data Engineer
- PDF collection strategy + licensing log
- Text extraction + cleaning pipeline
- Cleaning statistics table + impact analysis

## Member 2 — Tokenization & CPT Engineer
- Tokenizer loading, BOS/EOS wrapping, sequence packing
- Parquet export + token stats
- Model architecture audit + baseline inference table

## Member 3 — Training & Evaluation Engineer
- CPT training loop + loss callback + plotting
- Perplexity evaluation script (base vs CPT)
- Catastrophic forgetting comparison table

## Member 4 — QLoRA & Productization Engineer
- Instruction dataset generation (local)
- QLoRA SFT training + adapter save/load
- Notebook chat loop + adapter routing demo
- Final notebook cleanup and result narration

### Cross-check ownership
- All members review final notebook for reproducibility.
- One member runs a clean rerun before submission.

---

## 8) Suggested Timeline (Practical)

- **Day 1–2:** Data collection + extraction + cleaning
- **Day 3:** Tokenization + packed dataset + model audit
- **Day 4–5:** CPT pilot run + loss analysis + checkpoint
- **Day 6:** PPL + forgetting evaluation
- **Day 7:** Instruction dataset generation + split
- **Day 8–9:** QLoRA training + inference comparison
- **Day 10:** Chat routing demo + final charts/tables + brief write-up

---

## 9) Risks and Mitigations

1. **OOM / CUDA memory errors**
   - Reduce seq length, batch size, use grad accumulation, 4-bit quantization, checkpointing.

2. **System RAM pressure (1–4 GB sessions)**
   - Stream data from disk where possible, avoid loading full corpus in memory, and use smaller parquet shards.

3. **Loss not decreasing**
   - Verify pretrained model load (not random init), reduce LR, increase warmup.

4. **Overfitting / forgetting**
   - Fewer CPT steps, lower LR by 10×, early stop on eval trend.

5. **Low-quality synthetic instructions**
   - Add filtering rules (min length, remove duplicates, remove unsupported claims).

6. **Storage cap (5–10 GB) exceeded**
   - Keep one final checkpoint, remove temporary cache files, and archive reports only.

7. **Environment inconsistency (Colab vs server)**
   - Pin package versions and log system info in notebook.

---

## 10) Deliverables Checklist (Single Notebook + Artifacts)

- One notebook with all Part A + Part B sections
- Cleaning stats table + impact commentary
- Token/packing stats table
- Model architecture audit table
- Baseline prompt outputs (pre-CPT)
- CPT loss curve
- Base vs CPT perplexity table
- Catastrophic forgetting table
- Instruction dataset creation details + prompt template
- QLoRA config and training summary
- Final domain prompt comparison table
- Chat loop routing demo
- Brief conclusion (what improved, what degraded, next improvements)

---

## 11) Recommended Package Stack

- `transformers`
- `datasets`
- `accelerate`
- `peft`
- `trl`
- `bitsandbytes`
- `torch`
- `pandas`, `pyarrow`
- `matplotlib` / `seaborn`
- `pymupdf` (or `pypdf`)
- `langdetect`

Pin versions in notebook first setup cell for reproducibility.