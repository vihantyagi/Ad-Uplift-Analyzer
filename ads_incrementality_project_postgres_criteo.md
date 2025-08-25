
# Ads Incrementality Finder — **Postgres + Criteo Uplift (Hugging Face)**

> **One-line goal:** Answer *“Which audience groups actually get more clicks **because** we showed an ad?”*  
> If lift is **positive**, show more ads there. If **zero/negative**, stop wasting money.

This version uses **PostgreSQL (local)** instead of DuckDB and pulls the **Criteo Uplift Prediction** dataset **directly from Hugging Face**. It stays **LLM-friendly** (Cursor/Claude/GPT) and doable in ≈2 days.

**Stack**
- **Data & DB:** PostgreSQL (local), CSV import/export
- **Data source:** Hugging Face Datasets → **Criteo Uplift (treatment/visit/conversion)**
- **Python libs:** `datasets`, `pandas`, `psycopg2-binary`, `mlflow`
- **Dashboard:** Tableau (KPI + Top segments)
- **Optional:** MATLAB (tiny profit threshold helper)

---

## 0) Project Layout (copy this tree)

```
ads-incrementality/
├─ data/
│  ├─ raw/
│  │  └─ criteo_sample.csv          # small subset for local testing
│  └─ processed/
├─ reports/                          # CSVs for Tableau + summary
├─ src/
│  ├─ load_criteo_to_csv.py         # pull from HF → CSV (sample or full)
│  ├─ pg_init.sql                   # schema + materialized views
│  ├─ export_reports.sql            # \copy top tables to reports/
│  ├─ compute_lift_notes.md         # notes for LLM (optional)
│  ├─ log_mlflow.py                 # log one run
│  └─ .env                          # PG_URL=postgresql://postgres:secret@localhost:5432/adsdb
├─ tableau/                          # workbook or screenshots
├─ matlab/                           # optional MATLAB live script
└─ README.md                         # this file
```

---

## 1) Install requirements

```bash
# Python libs
pip install datasets pandas psycopg2-binary mlflow

# PostgreSQL (choose one)
# A) Docker (recommended)
docker run --name pg-ads -e POSTGRES_PASSWORD=secret \
  -p 5432:5432 -v "$PWD":/work -d postgres:16

# B) macOS Homebrew (alternative)
# brew install postgresql@16
# brew services start postgresql@16
```

Create a DB and set a connection string:

```bash
# inside container
docker exec -it pg-ads psql -U postgres -c "CREATE DATABASE adsdb;"
# env file for scripts
echo "PG_URL=postgresql://postgres:secret@localhost:5432/adsdb" > src/.env
```

---

## 2) Get the **Criteo Uplift** dataset (Hugging Face) → CSV

**What you get:** rows with **treatment** (saw ad or not), **visit** (clicked/visited), **conversion** (bought), and multiple anonymous features.

We’ll **sample** to keep it light locally (e.g., 1–3 million rows). You can scale later.

```python
# src/load_criteo_to_csv.py
import os, math, pandas as pd
from datasets import load_dataset

OUT = "data/raw/criteo_sample.csv"
N_ROWS = int(os.getenv("CRITEO_ROWS", "1000000"))  # change if you want more

# Try common dataset id; adjust if needed (LLM can auto-fix)
# Known HF id is often: "criteo-uplift-v2.1"
ds = load_dataset("criteo-uplift-v2.1", split="train")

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
```

Run it:
```bash
python src/load_criteo_to_csv.py
```

You now have a CSV like:
```
treatment,visit,conversion,seg1,seg2,seg3
1,0,A,catA,US,evening
0,1,B,catB,CA,morning
...
```
(Types will vary; we’ll treat segments as TEXT in Postgres.)

---

## 3) Create tables & views in **Postgres**

```sql
-- src/pg_init.sql

-- Connect to adsdb before running (psql or docker exec)

-- 1) Raw table
DROP TABLE IF EXISTS criteo_raw;
CREATE TABLE criteo_raw (
  treatment   BOOLEAN,
  visit       BOOLEAN,
  conversion  BOOLEAN,
  seg1        TEXT,
  seg2        TEXT,
  seg3        TEXT
);

-- 2) Import CSV (use \copy from psql shell)
-- \copy criteo_raw FROM 'data/raw/criteo_sample.csv' CSV HEADER

-- 3) Clean booleans if they came as 0/1 or strings
-- Make a safe copy with normalized types
DROP TABLE IF EXISTS criteo;
CREATE TABLE criteo AS
SELECT
  CASE
    WHEN treatment IN ('1','true',1,TRUE) THEN TRUE ELSE FALSE
  END AS treatment,
  CASE
    WHEN visit IN ('1','true',1,TRUE) THEN TRUE ELSE FALSE
  END AS visit,
  CASE
    WHEN conversion IN ('1','true',1,TRUE) THEN TRUE ELSE FALSE
  END AS conversion,
  seg1::TEXT, seg2::TEXT, seg3::TEXT
FROM criteo_raw;

-- 4) Aggregation by segment and treatment
DROP MATERIALIZED VIEW IF EXISTS seg_agg CASCADE;
CREATE MATERIALIZED VIEW seg_agg AS
SELECT
  seg1, seg2, seg3, treatment,
  COUNT(*)::BIGINT            AS impressions,
  SUM(visit::INT)             AS visits,
  SUM(conversion::INT)        AS conversions
FROM criteo
GROUP BY 1,2,3,4;

-- 5) Lift (VISIT) — treated vs control side-by-side
DROP MATERIALIZED VIEW IF EXISTS seg_lift_visit;
CREATE MATERIALIZED VIEW seg_lift_visit AS
WITH t AS (
  SELECT seg1, seg2, seg3, impressions AS imp_t, visits AS v_t
  FROM seg_agg WHERE treatment = TRUE
),
c AS (
  SELECT seg1, seg2, seg3, impressions AS imp_c, visits AS v_c
  FROM seg_agg WHERE treatment = FALSE
)
SELECT
  t.seg1, t.seg2, t.seg3,
  CASE WHEN imp_t > 0 THEN v_t::FLOAT/imp_t ELSE 0 END AS ctr_treated,
  CASE WHEN imp_c > 0 THEN v_c::FLOAT/imp_c ELSE 0 END AS ctr_control,
  CASE WHEN imp_t > 0 AND imp_c > 0
       THEN (v_t::FLOAT/imp_t) - (v_c::FLOAT/imp_c) ELSE 0 END AS lift,
  CASE WHEN imp_t > 0 AND imp_c > 0
       THEN imp_t * ((v_t::FLOAT/imp_t) - (v_c::FLOAT/imp_t)) ELSE 0 END AS extra_clicks,
  imp_t, imp_c
FROM t JOIN c USING (seg1, seg2, seg3);

-- 6) Lift (CONVERSION) — optional
DROP MATERIALIZED VIEW IF EXISTS seg_lift_conv;
CREATE MATERIALIZED VIEW seg_lift_conv AS
WITH t AS (
  SELECT seg1, seg2, seg3, impressions AS imp_t, conversions AS cv_t
  FROM seg_agg WHERE treatment = TRUE
),
c AS (
  SELECT seg1, seg2, seg3, impressions AS imp_c, conversions AS cv_c
  FROM seg_agg WHERE treatment = FALSE
)
SELECT
  t.seg1, t.seg2, t.seg3,
  CASE WHEN imp_t > 0 THEN cv_t::FLOAT/imp_t ELSE 0 END AS cvr_treated,
  CASE WHEN imp_c > 0 THEN cv_c::FLOAT/imp_c ELSE 0 END AS cvr_control,
  CASE WHEN imp_t > 0 AND imp_c > 0
       THEN (cv_t::FLOAT/imp_t) - (cv_c::FLOAT/imp_c) ELSE 0 END AS lift,
  CASE WHEN imp_t > 0 AND imp_c > 0
       THEN imp_t * ((cv_t::FLOAT/imp_t) - (cv_c::FLOAT/imp_t)) ELSE 0 END AS extra_conversions,
  imp_t, imp_c
FROM t JOIN c USING (seg1, seg2, seg3);

-- 7) Overall KPIs
DROP MATERIALIZED VIEW IF EXISTS overall_kpis;
CREATE MATERIALIZED VIEW overall_kpis AS
SELECT
  AVG(CASE WHEN treatment THEN visit::INT END)::FLOAT AS overall_ctr_treated,
  AVG(CASE WHEN NOT treatment THEN visit::INT END)::FLOAT AS overall_ctr_control,
  (AVG(CASE WHEN treatment THEN visit::INT END)::FLOAT -
   AVG(CASE WHEN NOT treatment THEN visit::INT END)::FLOAT) AS overall_lift_visit,
  AVG(CASE WHEN treatment THEN conversion::INT END)::FLOAT AS overall_cvr_treated,
  AVG(CASE WHEN NOT treatment THEN conversion::INT END)::FLOAT AS overall_cvr_control,
  (AVG(CASE WHEN treatment THEN conversion::INT END)::FLOAT -
   AVG(CASE WHEN NOT treatment THEN conversion::INT END)::FLOAT) AS overall_lift_conv
FROM criteo;
```

**Run the SQL:**

```bash
# open a psql shell
docker exec -it pg-ads psql -U postgres -d adsdb -f src/pg_init.sql

# import the CSV into criteo_raw
docker exec -it pg-ads psql -U postgres -d adsdb -c "\copy criteo_raw FROM '/work/data/raw/criteo_sample.csv' CSV HEADER"

# re-run the parts after import to populate views (seg_agg, seg_lift_*)
docker exec -it pg-ads psql -U postgres -d adsdb -f src/pg_init.sql
```

---

## 4) Export CSVs for Tableau

```sql
-- src/export_reports.sql

\copy (SELECT * FROM seg_lift_visit ORDER BY extra_clicks DESC)
TO 'reports/top_segments_visit.csv' CSV HEADER;

\copy (SELECT * FROM seg_lift_conv ORDER BY extra_conversions DESC)
TO 'reports/top_segments_conv.csv' CSV HEADER;

\copy (SELECT * FROM overall_kpis)
TO 'reports/summary.csv' CSV HEADER;
```

Run it:
```bash
docker exec -it pg-ads psql -U postgres -d adsdb -f src/export_reports.sql
```

Outputs created:
- `reports/top_segments_visit.csv` (for **visit-lift** bars)
- `reports/top_segments_conv.csv` (for **conversion-lift**, optional)
- `reports/summary.csv` (KPI cards: treated vs control, lifts)

---

## 5) Log results with **MLflow**

```python
# src/log_mlflow.py
import mlflow, pandas as pd

s = pd.read_csv("reports/summary.csv").iloc[0]
with mlflow.start_run(run_name="incrementality_postgres_criteo_v1"):
    for k in s.index:
        mlflow.log_metric(k, float(s[k]))
    mlflow.log_artifact("reports/top_segments_visit.csv")
    mlflow.log_artifact("reports/summary.csv")
print("Logged to MLflow.")
```

Run:
```bash
python src/log_mlflow.py
# optional: mlflow ui   (http://127.0.0.1:5000)
```

---

## 6) Tableau — one simple dashboard

Connect Tableau to:
- `reports/top_segments_visit.csv` (main bar chart by `extra_clicks`)
- `reports/summary.csv` (KPI cards: treated CTR, control CTR, lift; and CVR if you like)

**Build:**
- KPI cards → from `summary.csv`:  
  - `overall_ctr_treated`, `overall_ctr_control`, `overall_lift_visit`
- Bar chart → from `top_segments_visit.csv`:  
  - X: `extra_clicks` (desc)  
  - Y: a concat label `seg1 / seg2 / seg3` or separate rows/columns  
- Filters: `seg1`, `seg2`, `seg3`

Export 2 screenshots to `tableau/` and paste into README.

---

## 7) (Optional) MATLAB: Profit Threshold Helper

Pick a **lift threshold** so you only show ads when it’s profitable.

Assume:
- `value_per_click = 1.00`
- `cost_per_impression = 0.001`

Profit per impression ≈ `lift * value_per_click − cost_per_impression`

**Sketch (matlab/threshold.mlx):**
1. Read `reports/top_segments_visit.csv`
2. For `th` from 0.000 to 0.050 step 0.001:
   - Keep segments with `lift >= th`
   - Total profit = Σ `(lift * vpc − cpi) * imp_t`
3. Output best `th` to `reports/threshold.csv` and export the curve as PNG.

---

## 8) README Notes / Resume bullets

**Problem:** Find where ads truly **add clicks** (incremental lift), not just correlation.  
**Method:** Use **Criteo Uplift** (randomized treatment). Aggregate by simple segments (`seg1/2/3`), compute **treated vs control CTR/CVR**, derive **lift** & **extra clicks**.  
**Results (example):** Overall visit-lift = **+0.6pp**; top segments by `extra_clicks` listed in dashboard.  
**Action:** Increase spend on high-lift segments; reduce or suppress zero/negative-lift segments.  
**Stack:** Hugging Face Datasets → CSV, **Postgres** (SQL & materialized views), **Tableau** (dashboard), **MLflow** (tracking), **MATLAB** (optional threshold).

**Resume bullets (copy):**
- Built an **incrementality finder** on the **Criteo uplift** dataset: computed **treated vs control** CTR/CVR by segment in **Postgres**, logged KPIs with **MLflow**, and visualized high-lift audiences in **Tableau**.  
- Identified **high-lift segments** and estimated **extra clicks/$ impact**, informing where to **increase** vs **cut** ad spend under budget constraints.

---

## 9) 2-Day Mini Plan

**Day 1**
- **AM:** Start Postgres (Docker) → create DB → run `load_criteo_to_csv.py` (sample 1M rows)
- **PM:** Run `pg_init.sql` → import CSV with `\copy` → re-run `pg_init.sql` to build views

**Day 2**
- **AM:** Export reports (`export_reports.sql`) → build Tableau (KPI + bars) → screenshots
- **PM:** Run `log_mlflow.py` → (optional) MATLAB threshold → finalize README

---

## 10) Troubleshooting

- **Dataset id/name:** If `load_dataset("criteo-uplift-v2.1")` fails, ask your LLM to correct the exact HF ID. Common fields include `treatment`, `visit`, `conversion`, plus anonymized feature cols.  
- **Booleans in CSV:** We normalize 0/1/true/false to real booleans in SQL.  
- **Tiny/huge segments:** Filter out segments with very small `imp_t` or `imp_c` to avoid noisy lifts.  
- **Performance:** Materialized views let you recompute once, then query quickly; for larger samples, add simple indexes:  
  ```sql
  CREATE INDEX ON criteo (seg1, seg2, seg3, treatment);
  CREATE INDEX ON seg_agg (seg1, seg2, seg3, treatment);
  ```

---

**Done.** Small SQL + small Python + one dashboard = strong business story.
