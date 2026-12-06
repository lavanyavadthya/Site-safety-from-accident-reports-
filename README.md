# Site Safety Intelligence

A local prototype that converts construction accident narratives into structured fields and retrieves up to three similar past reports for a pre-task safety discussion.

## Included features

- CSV ingestion with selectable record ID, narrative and optional coded outcome columns.
- Basic cleaning: removes blank narratives and duplicate record IDs while preserving original narrative text.
- Rule/keyword extraction for cause, activity, equipment and possible control terms.
- Optional local Ollama extraction using an open-weight model running on your own machine.
- TF-IDF cosine-similarity retrieval of the top three accident narratives.
- Pre-task warning view with source record IDs, similarity scores and control prompts.
- Optional descriptive activity–cause severity proportions when an outcome column is provided.
- Optional TF-IDF + Logistic Regression baseline using a separate human-labelled development CSV.

## Important scope and safety notes

1. This is a prototype, not a certified safety system.
2. The keyword extractor is a transparent baseline, not an LLM. It can miss context and may identify a control term without proving that the control was absent. Review all extracted fields.
3. Suggested controls are prompts for a competent safety professional to verify, not verified facts from a retrieved record.
4. Similarity does not establish causation.
5. Severity proportions describe supplied reported records only. They are not the probability that a worker will be injured during an activity.
6. The assignment requires the panel-assigned 150 records to remain isolated until final evaluation. Do not upload those records or coded labels during development.
7. No performance score is pre-filled. Report only measured results from the actual approved test run.

## Dataset

The PPT specifies OSHA construction accident narratives from 2015–2017 and requires the exact Kaggle dataset version, download date and file names to be recorded.

The dataset is not included in this repository. Obtain it from the dataset source permitted by your assignment and check its licence/terms. Keep an untouched original copy. Upload the relevant CSV through the app.

Recommended fields:
- Stable report/accident ID.
- Accident narrative/abstract.
- Optional coded injury outcome/degree column.

Column names vary by download. Select the correct columns after upload.

## Run locally (4 commands)

Requirements: Python 3.10 or newer.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

After the final command, Streamlit opens the local app in your browser. Upload the dataset CSV in the sidebar.

## Optional local LLM extraction with Ollama

The app works without Ollama. For optional LLM mode:

1. Install Ollama from https://ollama.com and start its local service.
2. Pull a model your computer can run:

```bash
ollama pull qwen2.5:7b
```

3. In the app sidebar, enable **Use local Ollama extraction** and enter the exact local model tag. The default is `qwen2.5:7b`.

The app sends prompts only to the configured local Ollama endpoint. Do not use this option with sensitive data unless the local environment is approved by your organisation.

## Human-labelled development CSV format

Upload a separate CSV for baseline training with these column names:

```csv
narrative,cause
"Example narrative text for format only","fall from height"
"Another example narrative for format only","struck by object"
```

These rows are format illustrations, not real accident records. Use reviewed labels and the taxonomy in `LABELING_GUIDE.md`. The app performs an 80/20 stratified development validation split with random seed 42. It is not the panel's final 150-record test.

## Recommended final evaluation workflow

1. Freeze development data, taxonomy, prompts, model version and code.
2. Keep the assigned 150 records and coded labels inaccessible during development.
3. Hand-label all 150 narratives using the written guide; have a second reviewer independently label 50.
4. Lock predictions and human labels before revealing coded outcome fields.
5. Calculate cause precision, recall and macro-F1; field-level exact/relaxed match; Cohen's kappa for double-labelled categorical fields; and retrieval Precision@3 / mean relevance score for 20 planned-work queries.
6. Preserve record IDs, quotations, cleaning log, errors and model configuration for audit.
7. Populate the PPT with measured results only.

## Project structure

```text
site_safety_intelligence/
├── app.py
├── requirements.txt
├── README.md
├── LABELING_GUIDE.md
├── .gitignore
└── data/
    └── labelled_development_template.csv
```

## Reproducibility record to complete

- Dataset name/version:
- Download date:
- Source URL:
- Input file names:
- Number of records before/after cleaning:
- Code version / Git commit:
- Python and package versions:
- Ollama model tag and quantisation (if used):
- Prompt version (if used):
- Random seed: 42
- Hardware / operating environment:
