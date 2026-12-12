"""Shared helpers so no section depends on variables defined in another member's cells."""
import math
from typing import List

import numpy as np

from common.config import CONFIG, CPT_MODEL_DIR


def get_dtype():
    import torch
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(path=None):
    """Always the base model's tokenizer (never mix tokenizers). Pass CPT dir only if it was saved from the same one."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path or CONFIG["base_model_name"], trust_remote_code=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(**kwargs):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model_name"], torch_dtype=get_dtype(),
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True, **kwargs)


def load_cpt_model(**kwargs):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        str(CPT_MODEL_DIR), torch_dtype=get_dtype(),
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True, **kwargs)


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 120, **gen_kwargs) -> str:
    import torch
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    gen_kwargs.setdefault("do_sample", False)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kwargs)
    return tokenizer.decode(out[0], skip_special_tokens=True)


def compute_perplexity(model, token_sequences: List[List[int]]) -> float:
    import torch
    model.eval()
    losses = []
    for ids in token_sequences:
        x = torch.tensor([ids], dtype=torch.long).to(model.device)
        with torch.no_grad():
            losses.append(model(input_ids=x, labels=x).loss.item())
    m = float(np.mean(losses)) if losses else float("inf")
    return float(math.exp(m)) if np.isfinite(m) else float("inf")


def heldout_split_indices(n: int, ratio: float, seed: int):
    """Deterministic train/eval split of packed sequences. EVERYONE must use this so the
    10% held-out set is identical for CPT training and perplexity evaluation."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_eval = max(1, int(ratio * n))
    return perm[n_eval:].tolist(), perm[:n_eval].tolist()
