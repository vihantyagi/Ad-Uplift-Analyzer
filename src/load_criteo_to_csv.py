# src/load_criteo_to_csv.py
import os, math, pandas as pd
from datasets import load_dataset

OUT = "data/raw/criteo_sample.csv"
N_ROWS = int(os.getenv("CRITEO_ROWS", "1000000"))  # change if you want more

# Updated dataset ID from Hugging Face
ds = load_dataset("criteo/criteo-uplift", split="train")

# Keep only needed columns
cols = list(ds.features.keys())
label_cols = [c for c in cols if c.lower() in ("treatment","visit","conversion")]
feat_cols = [c for c in cols if c not in label_cols]

# Convert to pandas in chunks (to avoid big RAM)
step = max(1, math.floor(len(ds) / N_ROWS)) if len(ds) > N_ROWS else 1
rows = ds.select(range(0, len(ds), step))
pdf = rows.to_pandas()

# Ensure expected columns exist; simple sanity rename if needed
renames = {}
for c in pdf.columns:
    cl = c.lower()
    if cl in ["treatment","treat"]:
        renames[c] = "treatment"
    elif cl in ["visit","visited","click","clicked"]:
        renames[c] = "visit"
    elif cl in ["conversion","converted","purchase","label"]:
        renames[c] = "conversion"
pdf = pdf.rename(columns=renames)

# Fill obvious nulls
for c in ["treatment","visit","conversion"]:
    if c in pdf.columns:
        pdf[c] = pdf[c].fillna(0).astype(int)

# Pick 2–3 low-cardinality features for segments automatically
# (LLM can refine this; for now, pick first few features with <= 50 unique values)
seg_candidates = []
for c in pdf.columns:
    if c in ["treatment","visit","conversion"]:
        continue
    nunique = pdf[c].nunique(dropna=True)
    if nunique <= 50:
        seg_candidates.append(c)
    if len(seg_candidates) >= 3:
        break

# If not enough small-cardinality features, bucket numerics
for c in pdf.columns:
    if len(seg_candidates) >= 3:
        break
    if pd.api.types.is_numeric_dtype(pdf[c]) and c not in ["treatment","visit","conversion"]:
        pdf[f"{c}_bucket"] = pd.qcut(pdf[c], q=5, duplicates="drop")
        seg_candidates.append(f"{c}_bucket")

# Keep only required cols for the SQL pipeline
keep = ["treatment","visit","conversion"] + seg_candidates
pdf = pdf[keep]

# Uniform names for segments
seg_names = []
for i, c in enumerate([k for k in keep if k not in ["treatment","visit","conversion"]], start=1):
    new = f"seg{i}"
    pdf.rename(columns={c:new}, inplace=True)
    seg_names.append(new)

os.makedirs("data/raw", exist_ok=True)
pdf.to_csv(OUT, index=False)
print(f"Wrote {OUT} with segments: {seg_names}")