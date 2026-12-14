"""Generate tiny synthetic data for every handoff in CONTRACT.md so all 4 members can work in parallel.

    python tools/make_synthetic_data.py                 # data + reports (fast, no network needed if tokenizer cached/else fallback)
    python tools/make_synthetic_data.py --tiny-model    # also build a tiny random CPT checkpoint in artifacts/ (needs tokenizer download)

All generated files are prefixed `synthetic_` (except fixed-name handoff files) and are SAFE TO OVERWRITE.
They are for pipeline development only: never report results from them.
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import config as C  # noqa: E402

# ---------------------------------------------------------------- source text
GOOD_DOCS = {
    "synthetic_preventive_maintenance": (
        "Preventive maintenance is a planned maintenance strategy performed at fixed intervals to reduce the "
        "likelihood of equipment failure. For CNC machines, typical tasks include lubricating guideways and ball "
        "screws, inspecting spindle bearings, replacing coolant filters, and verifying axis backlash. A maintenance "
        "schedule is usually based on operating hours rather than calendar time. Technicians record each task in a "
        "computerised maintenance management system so that trends in downtime can be analysed. Compared with "
        "reactive maintenance, a preventive programme lowers unplanned stoppages, extends spindle life, and makes "
        "production planning more predictable. Condition monitoring, such as vibration and temperature sensing, "
        "can be added to trigger maintenance only when measurements drift beyond agreed limits."
    ),
    "synthetic_injection_molding_defects": (
        "Injection molding defects commonly include short shots, flash, sink marks, warpage, and weld lines. Short "
        "shots occur when the cavity does not fill completely, often because of low melt temperature, low injection "
        "pressure, or blocked vents. Flash appears when molten plastic escapes the parting line, usually due to "
        "excessive injection pressure or insufficient clamp force. Sink marks are depressions caused by uneven "
        "cooling of thick sections, and they can be reduced by increasing packing pressure and holding time. "
        "Warpage results from differential shrinkage, so uniform wall thickness and balanced cooling channels are "
        "recommended. A systematic process window study helps operators find stable temperature, pressure, and "
        "cycle time settings."
    ),
    "synthetic_oee_overview": (
        "Overall Equipment Effectiveness, or OEE, measures how well a manufacturing operation uses its scheduled "
        "production time. It is the product of three factors: availability, performance, and quality. Availability "
        "accounts for stops such as breakdowns and changeovers. Performance compares actual cycle time to the ideal "
        "cycle time, capturing slow cycles and minor stops. Quality is the share of produced parts that are good on "
        "the first pass. An OEE of eighty-five percent is often cited as world class for discrete manufacturing. "
        "Tracking OEE by shift and by machine highlights the largest loss categories and guides improvement "
        "projects such as quick changeover, preventive maintenance, and operator training."
    ),
    "synthetic_shift_handover": (
        "Shift handover documentation ensures that production status, quality issues, and safety concerns are "
        "communicated clearly between outgoing and incoming teams. A good handover note lists the current "
        "production order, machine alarms, open maintenance requests, material shortages, and any deviations from "
        "the standard work instruction. Supervisors should confirm that lockout and tagout status is recorded for "
        "any equipment under repair. Using a standard template reduces missed information and shortens the "
        "handover meeting. Digital logbooks allow managers to search past entries when investigating recurring "
        "downtime or quality escapes on assembly lines."
    ),
    "synthetic_downtime_assembly": (
        "Downtime on assembly lines is typically grouped into planned stops, such as scheduled maintenance and "
        "changeovers, and unplanned stops, such as equipment breakdowns, material starvation, and quality holds. "
        "Starvation happens when an upstream station fails to deliver parts on time, while blocking occurs when a "
        "downstream station cannot accept parts. Line balancing reduces idle time by distributing work content "
        "evenly across stations. Andon systems alert supervisors immediately when a station stops, which shortens "
        "response time. Root cause analysis methods such as the five whys and Pareto charts help teams prioritise "
        "the few causes that account for most lost minutes."
    ),
}

# Deliberately "dirty" files so the cleaning pipeline has something to remove (for Member 1).
DIRTY_DOCS = {
    "synthetic_duplicate_oee": GOOD_DOCS["synthetic_oee_overview"],  # exact duplicate
    "synthetic_too_short": "Machine inspected. OK.",  # fails length filter
    "synthetic_non_english": (
        "La maintenance preventive est une strategie de maintenance planifiee realisee a intervalles reguliers "
        "afin de reduire la probabilite de panne des equipements. Pour les machines a commande numerique, les "
        "taches courantes comprennent la lubrification des glissieres, le controle des roulements de broche et le "
        "remplacement des filtres du liquide de refroidissement. Un calendrier de maintenance est generalement "
        "fonde sur les heures de fonctionnement plutot que sur le temps calendaire pour mieux suivre l'usure."
    ),
}

QA_PAIRS = [
    ("What is preventive maintenance?", "Preventive maintenance is a planned strategy performed at fixed intervals to reduce the likelihood of equipment failure."),
    ("List typical preventive maintenance tasks for CNC machines.", "Typical tasks include lubricating guideways and ball screws, inspecting spindle bearings, replacing coolant filters, and verifying axis backlash."),
    ("What are maintenance schedules usually based on?", "They are usually based on operating hours rather than calendar time."),
    ("Why do technicians use a maintenance management system?", "They record each task so that trends in downtime can be analysed."),
    ("How can condition monitoring improve maintenance?", "Vibration and temperature sensing can trigger maintenance only when measurements drift beyond agreed limits."),
    ("What causes short shots in injection molding?", "Short shots occur when the cavity does not fill completely, often due to low melt temperature, low injection pressure, or blocked vents."),
    ("What causes flash in injection molding?", "Flash appears when molten plastic escapes the parting line, usually due to excessive injection pressure or insufficient clamp force."),
    ("How can sink marks be reduced?", "Sink marks can be reduced by increasing packing pressure and holding time."),
    ("Why does warpage occur?", "Warpage results from differential shrinkage, so uniform wall thickness and balanced cooling channels are recommended."),
    ("What does a process window study help with?", "It helps operators find stable temperature, pressure, and cycle time settings."),
    ("What does OEE measure?", "OEE measures how well a manufacturing operation uses its scheduled production time."),
    ("Which three factors make up OEE?", "OEE is the product of availability, performance, and quality."),
    ("What does the availability factor of OEE account for?", "Availability accounts for stops such as breakdowns and changeovers."),
    ("What OEE value is often cited as world class?", "An OEE of eighty-five percent is often cited as world class for discrete manufacturing."),
    ("Why track OEE by shift and machine?", "It highlights the largest loss categories and guides improvement projects."),
    ("What should a shift handover note include?", "It should list the production order, machine alarms, open maintenance requests, material shortages, and deviations from the standard work instruction."),
    ("Why use a standard handover template?", "A standard template reduces missed information and shortens the handover meeting."),
    ("What is the difference between starvation and blocking on an assembly line?", "Starvation happens when an upstream station fails to deliver parts on time, while blocking occurs when a downstream station cannot accept parts."),
    ("How do andon systems help?", "Andon systems alert supervisors immediately when a station stops, which shortens response time."),
    ("Which methods help prioritise downtime causes?", "Root cause analysis methods such as the five whys and Pareto charts help teams prioritise the few causes that account for most lost minutes."),
]


# ---------------------------------------------------------------- tiny PDF writer (stdlib only)
def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(path: Path, text: str, width: int = 90, lines_per_page: int = 45):
    lines = textwrap.wrap(text, width=width) or [""]
    pages = [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)]
    objs = []  # 1-based object numbers
    n_pages = len(pages)
    # 1 catalog, 2 pages, 3 font, then (page, content) pairs
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n_pages))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, pl in enumerate(pages):
        content_no = 5 + 2 * i
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_no} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        stream = "BT /F1 11 Tf 14 TL 50 750 Td\n" + "\n".join(f"({_pdf_escape(l)}) '" for l in pl) + "\nET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode("latin-1", "replace")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


# ---------------------------------------------------------------- generators
def gen_raw_pdfs():
    for name, text in {**GOOD_DOCS, **DIRTY_DOCS}.items():
        write_pdf(C.RAW_PDF_DIR / f"{name}.pdf", text)
    print(f"[M1] raw_pdfs: {len(GOOD_DOCS) + len(DIRTY_DOCS)} PDFs "
          f"({len(GOOD_DOCS)} clean, {len(DIRTY_DOCS)} dirty: duplicate/short/non-English)")


def gen_processed_txt():
    for name, text in GOOD_DOCS.items():
        (C.PROCESSED_TXT_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"[M2] processed_txt: {len(GOOD_DOCS)} cleaned docs (what M1's pipeline should output)")


def gen_cleaning_stats():
    import pandas as pd
    total = len(GOOD_DOCS) + len(DIRTY_DOCS)
    rows = [("before_cleaning", total), ("after_length_filter", total - 1),
            ("after_deduplication", total - 2), ("after_language_filter", len(GOOD_DOCS))]
    df = pd.DataFrame(rows, columns=["step", "doc_count"])
    df["removed_since_prev"] = df["doc_count"].shift(1) - df["doc_count"]
    df.to_csv(C.REPORTS_DIR / "synthetic_cleaning_stats.csv", index=False)
    print("[M1] reports/synthetic_cleaning_stats.csv")


def _token_stream(n_tokens):
    """Real tokenizer if available (offline cache or network), else deterministic fake ids."""
    try:
        from common.helpers import load_tokenizer
        tok = load_tokenizer()
        ids_per_doc = []
        for text in GOOD_DOCS.values():
            ids = tok.encode(text, add_special_tokens=False)
            bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
            ids_per_doc.append([bos] + ids + [tok.eos_token_id])
        stream = []
        while len(stream) < n_tokens:  # cycle docs to reach the size we need
            for ids in ids_per_doc:
                stream.extend(ids)
        return stream, "real tokenizer", tok.vocab_size if hasattr(tok, "vocab_size") else None
    except Exception as e:  # noqa: BLE001
        import numpy as np
        rng = np.random.RandomState(C.SEED)
        return rng.randint(0, 151000, size=n_tokens).tolist(), f"FAKE ids (tokenizer unavailable: {type(e).__name__})", None


def gen_packed(n_rows=40):
    import pandas as pd
    L = C.CONFIG["max_seq_len"]
    stream, how, _ = _token_stream(n_rows * L)
    packed = [stream[i * L:(i + 1) * L] for i in range(n_rows)]
    pd.DataFrame({"input_ids": packed}).to_parquet(C.PACKED_PARQUET, index=False)
    pd.DataFrame([{"total_tokens": n_rows * L, "avg_doc_tokens": float(n_rows * L / len(GOOD_DOCS)),
                   "num_packed_sequences": n_rows, "max_seq_len": L}]).to_csv(
        C.REPORTS_DIR / "synthetic_token_stats.csv", index=False)
    print(f"[M2->M3] packed parquet: {n_rows} x {L} tokens using {how}")


def gen_instructions():
    rows = [{"instruction": q, "response": a} for q, a in QA_PAIRS]
    import random
    random.Random(C.SEED).shuffle(rows)
    n_eval = int(C.CONFIG["instruction_split_ratio"] * len(rows))
    ev, tr = rows[:n_eval], rows[n_eval:]
    for path, data in ((C.INSTR_TRAIN_JSONL, tr), (C.INSTR_EVAL_JSONL, ev)):
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n", encoding="utf-8")
    print(f"[M4] instructions: train={len(tr)} eval={len(ev)}")


def gen_tiny_model():
    """Tiny RANDOM Qwen2 checkpoint + real tokenizer, so M4 can build/debug QLoRA before M3 finishes CPT."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(C.CONFIG["base_model_name"], trust_remote_code=True)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg)
    C.CPT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(C.CPT_MODEL_DIR)
    tok.save_pretrained(C.CPT_MODEL_DIR)
    print(f"[M3->M4] tiny RANDOM checkpoint in {C.CPT_MODEL_DIR} (garbage outputs; plumbing only)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny-model", action="store_true", help="also create a tiny random CPT checkpoint")
    args = ap.parse_args()
    C.ensure_dirs()
    gen_raw_pdfs()
    gen_processed_txt()
    gen_cleaning_stats()
    gen_packed()
    gen_instructions()
    if args.tiny_model:
        try:
            gen_tiny_model()
        except Exception as e:  # noqa: BLE001
            print(f"[skip] tiny model not created: {type(e).__name__}: {e}")
    print("\nValidating handoffs...")
    from common import contract_checks as cc
    print(" clean corpus docs:", cc.check_clean_corpus())
    print(" packed rows:", cc.check_packed_dataset())
    print(" instructions (train, eval):", cc.check_instruction_data())


if __name__ == "__main__":
    main()
