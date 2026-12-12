"""Shared configuration and paths. FROZEN: changes need agreement of all 4 members (see CONTRACT.md)."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = ROOT / "data" / "raw_pdfs"
PROCESSED_TXT_DIR = ROOT / "data" / "processed_txt"
PACKED_DIR = ROOT / "data" / "packed"
INSTR_DIR = ROOT / "data" / "instruction"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"

# Handoff artifacts (the ONLY way sections exchange data; see CONTRACT.md)
PACKED_PARQUET = PACKED_DIR / "packed_sequences.parquet"
CPT_MODEL_DIR = ARTIFACTS_DIR / "cpt_model_final"
INSTR_TRAIN_JSONL = INSTR_DIR / "instructions_train.jsonl"
INSTR_EVAL_JSONL = INSTR_DIR / "instructions_eval.jsonl"
ADAPTER_DIR = ARTIFACTS_DIR / "adapters" / "balanced_adapter_final"

CONFIG = {
    "domain": "manufacturing",  # or 'finance'
    "base_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "max_seq_len": 512,
    "eval_split_ratio": 0.10,
    "instruction_split_ratio": 0.20,
    "min_chars": 400,
    "max_cpt_steps": 600,
    "cpt_learning_rate": 2e-5,
    "cpt_warmup_ratio": 0.05,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "logging_steps": 10,
    "save_steps": 200,
    "qlora_learning_rate": 2e-4,
    "qlora_epochs": 2,
    "qlora_batch_size": 1,
    "qlora_grad_accum": 8,
}

# Fixed prompts: identical across all sections so results are comparable.
DOMAIN_PROMPTS = [
    "Explain preventive maintenance strategy for CNC machines in a factory.",
    "What are key causes of defects in injection molding and how to reduce them?",
    "How does Overall Equipment Effectiveness (OEE) help manufacturing operations?",
]
GENERAL_PROMPTS = [
    "The capital of France is...",
    "Water boils at...",
    "The speed of light is approximately...",
]


def ensure_dirs():
    for p in [RAW_PDF_DIR, PROCESSED_TXT_DIR, PACKED_DIR, INSTR_DIR, ARTIFACTS_DIR, REPORTS_DIR]:
        p.mkdir(parents=True, exist_ok=True)
