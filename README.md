# Manufacturability – Protein Solubility Prediction Using AI and Machine Learning

An end-to-end, beginner-friendly bioinformatics and machine learning project that predicts whether a protein is **Soluble (`1`)** or **Insoluble (`0`)** directly from its primary amino acid sequence using **ESM-2** pretrained protein language model embeddings and a **calibrated Support Vector Machine (SVM)** classifier, served through an interactive **Streamlit** web application.

---

## 1. Project Objective

In biopharmaceutical manufacturing and recombinant protein expression, protein insolubility (aggregation into inclusion bodies) is a major cause of failed production batches. This system:

1. Validates and preprocesses the provided `train.csv`, `valid.csv`, and `test.csv` datasets without data leakage.
2. Converts amino acid sequences into contextual numerical embeddings using a pretrained **ESM-2** transformer (`facebook/esm2_t6_8M_UR50D`).
3. Trains and tunes an **SVM** classifier (`StandardScaler` + `LinearSVC` / Nyström RBF-SVM) using the training and validation splits while keeping the test split completely untouched until final evaluation.
4. Calibrates prediction probabilities via cross-validated **Platt scaling** (`CalibratedClassifierCV`) so displayed confidence scores are statistically meaningful.
5. Provides a clean multi-page **Streamlit** web interface (**Protein Solubility Prediction System**) that loads the saved model directly without retraining.

---

## 2. Folder Structure

```text
Protein_Solubility_Prediction/
│
├── app.py                     # Streamlit web application
├── requirements.txt           # Compatible Python package dependencies
├── README.md                  # Setup and VS Code execution guide
├── .gitignore                 # Git ignore rules
├── .env.example               # Optional environment configuration template
│
├── input_data/                # Provided datasets (must contain label, aa_seq)
│   ├── train.csv              # 62,478 training records
│   ├── valid.csv              # 6,942 validation records
│   └── test.csv               # 2,001 testing records
│
├── src/                       # Modular Python source package
│   ├── __init__.py
│   ├── config.py              # Paths, constants, and environment configuration
│   ├── data_loader.py         # CSV loading and schema verification
│   ├── preprocessing.py       # Sequence validation, deduplication, leakage check
│   ├── feature_extraction.py  # ESM-2 batch embedding extraction & caching
│   ├── model_training.py      # SVM pipeline tuning, calibration, and saving
│   ├── evaluation.py          # Metrics, calibration curves, and report charts
│   └── prediction.py          # Inference helper used by Streamlit
│
├── models/                    # Saved SVM model and feature_config.json
├── embeddings/                # Cached ESM-2 .npz feature files
├── outputs/
│   ├── graphs/                # Confusion matrix, ROC, PR, calibration, distribution plots
│   └── reports/               # Dataset summary and evaluation reports (JSON & TXT)
│
├── scripts/
│   ├── prepare_data.py        # Phase 2: validate datasets & generate summary report
│   └── train_model.py         # Phase 3-5: extract ESM-2 features, train & evaluate SVM
│
└── tests/
    ├── __init__.py
    └── test_pipeline.py       # Automated pytest suite
```

---

## 3. API Keys & Model Downloads

- **No paid API keys are required.** All models and libraries used in this project are free and open-source.
- On the first run of `scripts/train_model.py` or `app.py`, the pretrained ESM-2 model weights (`facebook/esm2_t6_8M_UR50D`, ~31 MB) are downloaded automatically from the public Hugging Face Hub repository and cached locally. Subsequent runs work offline.
- Optional: If you want to specify a custom Hugging Face token or override the default ESM-2 model/device, copy `.env.example` to `.env` and fill in `HF_TOKEN`. Never hardcode credentials in source files.

---

## 4. Hardware & Memory Requirements

- **Minimum (CPU-only):** Python 3.10+, 8 GB RAM, ~2 GB free disk space.
  - Full ESM-2 embedding extraction on all 71,421 proteins runs efficiently on CPU using length-sorted batching, though it takes several minutes depending on CPU speed (embeddings are cached in `embeddings/` so extraction only runs once).
  - **Lightweight Development/Testing Option:** Pass `--max-samples 500` to `scripts/train_model.py` to test the full end-to-end pipeline in under a minute before running full-dataset extraction.
- **Recommended (GPU):** NVIDIA GPU with 4+ GB VRAM (CUDA) for significantly faster ESM-2 embedding extraction. The code detects CUDA automatically (`DEVICE=auto`).

---

## 5. Long Protein Sequence Strategy

ESM-2 has a maximum positional context window of **1,024 tokens** (`<cls>` + up to **1,022 amino acid residues** + `<eos>`). For proteins longer than 1,022 residues:

- **`chunk` (default):** Splits the sequence into non-overlapping windows of up to 1,022 residues, extracts residue-mean embeddings for each window, and computes a residue-length-weighted average across all windows.
- **`truncate` (optional via `--strategy truncate`):** Keeps the first 1,022 residues.

---

## 6. How to Run Locally in Visual Studio Code (Windows)

1. **Extract the ZIP file** (`Protein_Solubility_Prediction_Project.zip`) to a folder on your computer.
2. **Open the extracted folder** (`Protein_Solubility_Prediction`) in **Visual Studio Code** (`File -> Open Folder...`).
3. Open a new terminal in VS Code (`Terminal -> New Terminal`, using Command Prompt or PowerShell).
4. **Create a Python virtual environment:**
   ```cmd
   python -m venv venv
   ```
   *(If Windows reports `python` is not found, use `py -m venv venv`.)*
5. **Activate the virtual environment:**
   - In **Command Prompt (cmd)**:
     ```cmd
     venv\Scripts\activate
     ```
   - In **PowerShell**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
6. **Install dependencies** *(requires internet access)*:
   ```cmd
   pip install -r requirements.txt
   ```
7. **Run dataset validation and preprocessing:**
   ```cmd
   python scripts/prepare_data.py
   ```
8. **Run ESM-2 feature extraction, SVM training, and evaluation:**
   - Full dataset training *(requires internet on first run to download ESM-2 weights)*:
     ```cmd
     python scripts/train_model.py
     ```
   - Quick lightweight development/testing run (optional):
     ```cmd
     python scripts/train_model.py --max-samples 500
     ```
9. **Run automated tests (optional):**
   ```cmd
   python -m pytest -v
   ```
10. **Start the Streamlit web application:**
    ```cmd
    python -m streamlit run app.py
    ```
    *(Or `streamlit run app.py`.)* Then open the local URL printed in the terminal (typically `http://localhost:8501`) in your browser. The web app loads the saved model from `models/` directly without retraining.

---

## 7. Scientific Disclaimer

Calibrated confidence scores reflect statistical probability estimates learned from the training dataset via Platt scaling. They assist candidate prioritization and are **not a guarantee of biological or experimental solubility** under all expression hosts, buffers, or temperatures.
