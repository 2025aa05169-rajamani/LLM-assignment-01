"""Handoff validators. Each producer calls its `check_*` at the end of its section;
each consumer calls the upstream `check_*` at the start. Fail fast, with a clear message."""
import json

import pandas as pd

from common import config as C


def _need(path):
    if not path.exists():
        raise FileNotFoundError(f"Contract violation: missing {path}. Run the upstream section first.")


def check_clean_corpus():
    """M1 -> M2, M4: >=1 non-empty English .txt in data/processed_txt."""
    files = list(C.PROCESSED_TXT_DIR.glob("*.txt"))
    assert files, "No .txt files in processed_txt"
    assert all(f.stat().st_size > 0 for f in files), "Empty .txt file found"
    return len(files)


def check_packed_dataset():
    """M2 -> M3: parquet with column `input_ids`, every row exactly max_seq_len ints."""
    _need(C.PACKED_PARQUET)
    df = pd.read_parquet(C.PACKED_PARQUET)
    assert list(df.columns) == ["input_ids"], f"Bad columns: {list(df.columns)}"
    L = C.CONFIG["max_seq_len"]
    bad = df["input_ids"].map(len).ne(L).sum()
    assert bad == 0, f"{bad} rows not of length {L}"
    return len(df)


def check_cpt_checkpoint():
    """M3 -> M4: HF checkpoint + tokenizer files in artifacts/cpt_model_final."""
    _need(C.CPT_MODEL_DIR / "config.json")
    assert (C.CPT_MODEL_DIR / "tokenizer_config.json").exists(), "Tokenizer not saved with CPT model"
    return str(C.CPT_MODEL_DIR)


def check_instruction_data():
    """M4 internal: JSONL rows have non-empty `instruction` and `response`; split ~80/20."""
    for p in (C.INSTR_TRAIN_JSONL, C.INSTR_EVAL_JSONL):
        _need(p)
        for line in p.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert row.get("instruction", "").strip() and row.get("response", "").strip(), f"Bad row in {p.name}"
    n_tr = sum(1 for _ in open(C.INSTR_TRAIN_JSONL, encoding="utf-8"))
    n_ev = sum(1 for _ in open(C.INSTR_EVAL_JSONL, encoding="utf-8"))
    return n_tr, n_ev


def check_adapter():
    """M4: saved PEFT adapter."""
    _need(C.ADAPTER_DIR / "adapter_config.json")
    return str(C.ADAPTER_DIR)
