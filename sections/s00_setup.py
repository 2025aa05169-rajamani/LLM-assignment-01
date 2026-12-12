# %% id=78319a23 [markdown]
# # Domain-Specific LLM Pipeline Notebook
#
# ## Continual Pre-Training (Part A) + QLoRA Instruction Fine-Tuning (Part B)
#
# **Date:** 2026-11-15  
# **Team Size:** 4  
# **Execution:** University Server / Google Colab  
# **Domain:** Manufacturing (recommended) / Finance (alternate)
#
# ---
#
# ## Objectives
# 1. Build an end-to-end domain adaptation pipeline from raw PDFs.
# 2. Perform CPT on a pretrained causal LM with packed token sequences.
# 3. Evaluate domain gains using perplexity and check catastrophic forgetting.
# 4. Build local instruction dataset and run QLoRA SFT.
# 5. Demonstrate adapter-based routing chat loop.

# %% id=e0315808 [markdown]
# ## Notebook Contract (Inputs/Outputs/Error Modes)
#
# ### Inputs
# - Raw PDF files under `./data/raw_pdfs/`
# - Open-source base model from Hugging Face
#
# ### Outputs
# - Cleaned text corpus (`./data/processed_txt/`)
# - Packed token dataset parquet (`./data/packed/packed_sequences.parquet`)
# - CPT checkpoint (`./artifacts/cpt_model/`)
# - Instruction JSONL (`./data/instruction/`)
# - QLoRA adapter checkpoint (`./artifacts/adapters/`)
# - Plots and evaluation tables (`./reports/`)
#
# ### Common Error Modes
# - OOM during training → reduce seq length / batch size / use grad accumulation
# - Loss divergence → reduce LR, increase warmup ratio
# - Bad extraction from PDFs → fallback extraction parser and cleaning rules
# - Language filtering false positives → tune confidence thresholds

# %% id=2d8a1054
# ===== 0. Environment Setup & Reproducibility =====
import os
import re
import gc
import json
import math
import time
import random
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path('.')
RAW_PDF_DIR = ROOT / 'data' / 'raw_pdfs'
PROCESSED_TXT_DIR = ROOT / 'data' / 'processed_txt'
PACKED_DIR = ROOT / 'data' / 'packed'
INSTR_DIR = ROOT / 'data' / 'instruction'
ARTIFACTS_DIR = ROOT / 'artifacts'
REPORTS_DIR = ROOT / 'reports'

for p in [RAW_PDF_DIR, PROCESSED_TXT_DIR, PACKED_DIR, INSTR_DIR, ARTIFACTS_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

print('Directories initialized.')
print('RAW_PDF_DIR:', RAW_PDF_DIR.resolve())

# %% id=a9e019cf
# ===== 1. Config (edit these first) =====
CONFIG = {
    'domain': 'manufacturing',  # or 'finance'
    'base_model_name': 'Qwen/Qwen2.5-0.5B-Instruct',
    'max_seq_len': 512,
    'eval_split_ratio': 0.10,  # Part A eval holdout
    'instruction_split_ratio': 0.20,  # Part B eval holdout
    'min_chars': 400,  # length filter threshold
    'max_cpt_steps': 600,
    'cpt_learning_rate': 2e-5,
    'cpt_warmup_ratio': 0.05,
    'per_device_train_batch_size': 1,
    'gradient_accumulation_steps': 16,
    'logging_steps': 10,
    'save_steps': 200,
    'qlora_learning_rate': 2e-4,
    'qlora_epochs': 2,
    'qlora_batch_size': 1,
    'qlora_grad_accum': 16,
}

CONFIG
