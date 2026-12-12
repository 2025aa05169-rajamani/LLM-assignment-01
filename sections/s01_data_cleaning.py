# %% id=feacb1ec [markdown]
# ## Part A — Step 1: Data Collection, Extraction & Cleaning

# %% id=da82d841
# ===== 2. PDF Extraction (page-by-page) =====
# Install once if needed: pip install pymupdf langdetect

def extract_text_from_pdf(pdf_path: Path) -> str:
    import fitz  # PyMuPDF
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text('text') or ''
            pages.append(f'\n\n--- PAGE {i+1} ---\n{text}')
    return ''.join(pages)

def save_extracted_txt(raw_pdf_dir: Path, out_dir: Path) -> List[Path]:
    pdf_files = sorted(raw_pdf_dir.glob('*.pdf'))
    out_files = []
    for pdf in pdf_files:
        txt = extract_text_from_pdf(pdf)
        out_path = out_dir / (pdf.stem + '.txt')
        out_path.write_text(txt, encoding='utf-8', errors='ignore')
        out_files.append(out_path)
    return out_files

extracted_files = save_extracted_txt(RAW_PDF_DIR, PROCESSED_TXT_DIR)
print(f'Extracted {len(extracted_files)} documents to {PROCESSED_TXT_DIR}')

# %% id=c08ecd63
# ===== 3. Cleaning Pipeline: length -> dedup -> language filter =====
def normalize_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', errors='ignore')).hexdigest()

def is_english(text: str) -> bool:
    # Local lightweight detector
    from langdetect import detect
    sample = text[:3000] if len(text) > 3000 else text
    if len(sample.strip()) < 50:
        return False
    try:
        return detect(sample) == 'en'
    except Exception:
        return False

raw_files = sorted(PROCESSED_TXT_DIR.glob('*.txt'))
rows = []
for f in raw_files:
    t = f.read_text(encoding='utf-8', errors='ignore')
    rows.append({'file': f.name, 'raw_text': t, 'raw_chars': len(t)})

df = pd.DataFrame(rows)
before_count = len(df)

# Length filter
df['norm_text'] = df['raw_text'].map(normalize_text)
df = df[df['norm_text'].str.len() >= CONFIG['min_chars']].copy()
after_length = len(df)

# Deduplication (exact)
df['hash'] = df['norm_text'].map(text_hash)
df = df.drop_duplicates(subset=['hash']).copy()
after_dedup = len(df)

# Language filter
df['is_english'] = df['norm_text'].map(is_english)
df = df[df['is_english']].copy()
after_lang = len(df)

# Save cleaned docs
cleaned_paths = []
for _, r in df.iterrows():
    p = PROCESSED_TXT_DIR / r['file']
    p.write_text(r['norm_text'], encoding='utf-8')
    cleaned_paths.append(str(p))

stats = pd.DataFrame([
    {'step': 'before_cleaning', 'doc_count': before_count},
    {'step': 'after_length_filter', 'doc_count': after_length},
    {'step': 'after_deduplication', 'doc_count': after_dedup},
    {'step': 'after_language_filter', 'doc_count': after_lang},
])
stats['removed_since_prev'] = stats['doc_count'].shift(1) - stats['doc_count']
stats.to_csv(REPORTS_DIR / 'cleaning_stats.csv', index=False)
display(stats)

# %% id=5ca805d1
# ===== 4. Identify biggest impact cleaning step =====
tmp = stats.copy()
tmp = tmp.iloc[1:].copy()
tmp['removed_since_prev'] = tmp['removed_since_prev'].fillna(0)
largest_impact_row = tmp.sort_values('removed_since_prev', ascending=False).head(1)
display(largest_impact_row)

largest_step = largest_impact_row.iloc[0]['step'] if len(largest_impact_row) else 'N/A'
largest_removed = int(largest_impact_row.iloc[0]['removed_since_prev']) if len(largest_impact_row) else 0
print(f'Greatest impact step: {largest_step} (removed {largest_removed} docs)')
