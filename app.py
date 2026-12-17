
"""Streamlit Web Application: Protein Solubility Prediction System."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_REPORT_JSON_PATH,
    FEATURE_CONFIG_PATH,
    GRAPHS_DIR,
    MODEL_ARTIFACT_PATH,
    STANDARD_AMINO_ACIDS,
    TEST_CSV,
    TRAINING_METRICS_PATH,
)
from src.feature_extraction import ModelLoadError
from src.prediction import MissingModelArtifactError, ProteinSolubilityPredictor
from src.preprocessing import validate_sequence


st.set_page_config(
    page_title="Protein Solubility Prediction System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0d9488 100%);
        color: #ffffff;
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-card h1 {
        color: #ffffff;
        margin-bottom: 0.35rem;
        font-size: 2rem;
    }
    .hero-card p {
        color: #e2e8f0;
        margin-bottom: 0;
        font-size: 1.02rem;
    }
    .result-badge-soluble {
        background-color: #ecfdf5;
        border-left: 6px solid #10b981;
        color: #065f46;
        padding: 1.1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .result-badge-insoluble {
        background-color: #fef2f2;
        border-left: 6px solid #ef4444;
        color: #7f1d1d;
        padding: 1.1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_predictor() -> ProteinSolubilityPredictor:
    """Load the saved SVM model and ESM-2 extractor once per Streamlit server process."""
    predictor = ProteinSolubilityPredictor()
    predictor.load_artifacts()
    return predictor


@st.cache_data
def load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# TEST DATASET SAMPLE LOADING
# ============================================================

@st.cache_data
def load_real_test_samples() -> dict[str, list[str]]:
    """Load all soluble and insoluble sequences from test.csv."""

    samples: dict[str, list[str]] = {
        "soluble": [],
        "insoluble": [],
    }

    if not TEST_CSV.exists():
        return samples

    try:
        df = pd.read_csv(TEST_CSV)

        # Load all soluble sequences (label = 1).
        sol = df.loc[df["label"] == 1, "aa_seq"].dropna()

        # Load all insoluble sequences (label = 0).
        insol = df.loc[df["label"] == 0, "aa_seq"].dropna()

        samples["soluble"] = sol.astype(str).tolist()
        samples["insoluble"] = insol.astype(str).tolist()

    except Exception as exc:
        st.warning(f"Could not load test dataset samples: {exc}")

    return samples


def load_next_sample(sample_type: str) -> None:
    """
    Load the next soluble or insoluble sample.

    Each category maintains its own index.
    After reaching the last sequence, cycling starts again.
    """

    samples = load_real_test_samples().get(sample_type, [])

    if not samples:
        return

    # Maintain an independent index for each sample category.
    index_key = f"{sample_type}_sample_index"

    current_index = st.session_state.get(index_key, 0)

    # Calculate the current sample position.
    sample_index = current_index % len(samples)

    # Update the text area.
    st.session_state["seq_input"] = samples[sample_index]

    # Update the sample caption.
    st.session_state["sample_caption"] = (
        f"Loaded {sample_type} sample "
        f"{sample_index + 1} of {len(samples)}"
    )

    # Advance to the next sample for the next click.
    st.session_state[index_key] = (
        sample_index + 1
    ) % len(samples)


def clear_sequence_input() -> None:
    """Clear the sequence input and sample caption."""

    st.session_state["seq_input"] = ""
    st.session_state["sample_caption"] = ""


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> str:
    st.sidebar.title("Navigation")

    page = st.sidebar.radio(
        "Go to",
        options=[
            "Home",
            "Protein Prediction",
            "Model Information",
            "About Project",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("System Status")

    model_ready = (
        MODEL_ARTIFACT_PATH.exists()
        and FEATURE_CONFIG_PATH.exists()
    )

    if model_ready:
        st.sidebar.success("Saved SVM model detected")
    else:
        st.sidebar.warning("Trained model not found yet")
        st.sidebar.caption(
            "Run `python scripts/train_model.py` in VS Code terminal."
        )

    metrics = load_json_if_exists(str(TRAINING_METRICS_PATH))

    if metrics and "test_metrics" in metrics:
        tm = metrics["test_metrics"]

        st.sidebar.metric(
            "Test Accuracy",
            f"{tm['accuracy'] * 100:.2f}%",
        )

        if tm.get("roc_auc") is not None:
            st.sidebar.metric(
                "Test ROC-AUC",
                f"{tm['roc_auc']:.4f}",
            )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Manufacturability – Protein Solubility Prediction"
    )

    return page


# ============================================================
# HOME PAGE
# ============================================================

def render_home_page() -> None:

    st.markdown(
        """
        <div class="hero-card">
            <h1>Protein Solubility Prediction System</h1>
            <p>Manufacturability – Protein Solubility Prediction Using Artificial Intelligence and Machine Learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.3, 1.0])

    with col1:

        st.subheader("Project Introduction")

        st.write(
            "Recombinant protein production is a cornerstone of modern biotechnology, "
            "pharmaceuticals, and industrial enzyme manufacturing. A major bottleneck during "
            "expression is **protein insolubility**—when newly synthesized proteins misfold "
            "and aggregate into inclusion bodies instead of remaining soluble and functional."
        )

        st.write(
            "This system predicts whether a protein is **Soluble** or **Insoluble** directly "
            "from its primary amino acid sequence using contextual representations from the "
            "pretrained **ESM-2** protein language model and a **calibrated Support Vector Machine (SVM)**."
        )

        st.subheader("Project Objective")

        st.markdown(
            """
            - Accept protein amino acid sequences (plain text or FASTA format) with strict validation.
            - Extract deep contextual numerical embeddings using a pretrained **ESM-2** transformer.
            - Classify sequences as **Soluble (1)** or **Insoluble (0)** using a scaled **SVM** classifier.
            - Report **calibrated confidence scores** (Platt scaling) with transparent scientific caveats.
            - Provide interactive visualizations and evaluation metrics for reproducibility.
            """
        )

    with col2:

        st.subheader("Technologies Used")

        tech_df = pd.DataFrame(
            [
                ("Language", "Python 3"),
                ("Feature Extraction", "ESM-2 (Hugging Face Transformers + PyTorch)"),
                ("Classifier", "Support Vector Machine + StandardScaler (Scikit-learn)"),
                ("Calibration", "Platt Scaling (CalibratedClassifierCV)"),
                ("Data Processing", "Pandas & NumPy"),
                ("Web Frontend", "Streamlit"),
                ("Visualization", "Matplotlib & Plotly"),
            ],
            columns=["Layer", "Technology"],
        )

        st.dataframe(
            tech_df,
            width="stretch",
            hide_index=True,
        )

        summary = load_json_if_exists(str(DATASET_REPORT_JSON_PATH))

        if summary:

            st.subheader("Validated Dataset Overview")

            rows = []

            for split in ("train", "valid", "test"):

                s = summary["splits"][split]

                rows.append(
                    {
                        "Split": split.capitalize(),
                        "Records": f"{s['final_rows']:,}",
                        "Soluble (1)": (
                            f"{s['soluble_count']:,} "
                            f"({s['soluble_ratio'] * 100:.1f}%)"
                        ),
                        "Insoluble (0)": (
                            f"{s['insoluble_count']:,} "
                            f"({s['insoluble_ratio'] * 100:.1f}%)"
                        ),
                    }
                )

            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
            )


# ============================================================
# PROTEIN PREDICTION PAGE
# ============================================================

def render_prediction_page() -> None:

    st.title("Protein Solubility Prediction")

    st.write(
        "Enter an amino acid sequence below using the 20 standard amino acid letters "
        "(`ACDEFGHIKLMNPQRSTVWY`). Whitespace and optional `>FASTA` header lines are handled automatically."
    )

    # Load all real test dataset samples.
    samples = load_real_test_samples()

    # Initialize Streamlit session state.
    if "seq_input" not in st.session_state:
        st.session_state["seq_input"] = ""

    if "sample_caption" not in st.session_state:
        st.session_state["sample_caption"] = ""

    if "soluble_sample_index" not in st.session_state:
        st.session_state["soluble_sample_index"] = 0

    if "insoluble_sample_index" not in st.session_state:
        st.session_state["insoluble_sample_index"] = 0

    # --------------------------------------------------------
    # SAMPLE LOADING BUTTONS
    # --------------------------------------------------------

    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])

    with btn_col1:

        st.button(
            "Load Sample Soluble (test.csv)",
            disabled=not samples["soluble"],
            on_click=load_next_sample,
            args=("soluble",),
        )

    with btn_col2:

        st.button(
            "Load Sample Insoluble (test.csv)",
            disabled=not samples["insoluble"],
            on_click=load_next_sample,
            args=("insoluble",),
        )

    with btn_col3:

        st.button(
            "Clear Input",
            on_click=clear_sequence_input,
        )

    # Display the currently loaded sample number.
    if st.session_state["sample_caption"]:

        st.caption(st.session_state["sample_caption"])

    # --------------------------------------------------------
    # SEQUENCE INPUT
    # --------------------------------------------------------

    sequence_text = st.text_area(
        "Amino Acid Sequence",
        key="seq_input",
        height=170,
        placeholder=(
            "Example: MKKFFDSRREQGGSGLGSGSSGGGGSTSGLGSGYIGRVFGIGRQQVTVDEVLAEGGFAEIV..."
        ),
    )

    predict_clicked = st.button(
        "Predict Solubility",
        type="primary",
    )

    st.markdown("---")
    st.subheader("Results Section")

    if not predict_clicked:

        st.info(
            "Enter a valid amino acid sequence above and click "
            "**Predict Solubility** to view results."
        )

        return

    # --------------------------------------------------------
    # SEQUENCE VALIDATION
    # --------------------------------------------------------

    validation = validate_sequence(
        sequence_text,
        min_length=5,
    )

    if not validation.is_valid:

        st.error(validation.error_message)
        return

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    try:

        with st.spinner(
            "Loading saved SVM model and extracting ESM-2 embedding..."
        ):

            predictor = get_predictor()

            result = predictor.predict(
                validation.cleaned_sequence
            )

    except MissingModelArtifactError as exc:

        st.error(
            f"**Model Not Found:** {exc}\n\n"
            "Run `python scripts/prepare_data.py` and "
            "`python scripts/train_model.py` first."
        )

        return

    except ModelLoadError as exc:

        st.error(
            f"**ESM-2 Model Loading Error:** {exc}"
        )

        return

    except Exception as exc:

        st.error(
            f"**Prediction Failed:** {exc}"
        )

        return

    # --------------------------------------------------------
    # PREDICTION RESULT BANNER
    # --------------------------------------------------------

    if result.predicted_class == "Soluble":

        st.markdown(
            f"""
            <div class="result-badge-soluble">
                <h3 style="margin:0;">Prediction: SOLUBLE (Class 1)</h3>
                <p style="margin:0.35rem 0 0 0;">
                    Calibrated Confidence: <strong>{result.confidence:.2%}</strong> |
                    Sequence Length: <strong>{result.sequence_length:,} amino acids</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            f"""
            <div class="result-badge-insoluble">
                <h3 style="margin:0;">Prediction: INSOLUBLE (Class 0)</h3>
                <p style="margin:0.35rem 0 0 0;">
                    Calibrated Confidence: <strong>{result.confidence:.2%}</strong> |
                    Sequence Length: <strong>{result.sequence_length:,} amino acids</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # PREDICTION METRICS
    # --------------------------------------------------------

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Predicted Label",
        result.predicted_class,
    )

    m2.metric(
        "Calibrated Confidence",
        f"{result.confidence:.2%}",
    )

    m3.metric(
        "P(Soluble)",
        f"{result.soluble_probability:.2%}",
    )

    m4.metric(
        "P(Insoluble)",
        f"{result.insoluble_probability:.2%}",
    )

    # --------------------------------------------------------
    # PLOTLY CHARTS
    # --------------------------------------------------------

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        fig_prob = go.Figure(
            go.Bar(
                x=[
                    "Insoluble (0)",
                    "Soluble (1)",
                ],
                y=[
                    result.insoluble_probability * 100,
                    result.soluble_probability * 100,
                ],
                marker_color=[
                    "#ef4444",
                    "#10b981",
                ],
                text=[
                    f"{result.insoluble_probability:.1%}",
                    f"{result.soluble_probability:.1%}",
                ],
                textposition="auto",
            )
        )

        fig_prob.update_layout(
            title="Calibrated Class Probabilities (%)",
            yaxis_title="Probability (%)",
            yaxis_range=[0, 105],
            height=320,
            margin=dict(
                l=20,
                r=20,
                t=45,
                b=20,
            ),
        )

        st.plotly_chart(
            fig_prob,
            width="stretch",
        )

    with chart_col2:

        comp = result.sequence_composition

        comp_df = pd.DataFrame(
            {
                "Group": [
                    "Hydrophobic (AILMFWV)",
                    "Charged (DEKR)",
                    "Polar Uncharged (STNQYC)",
                ],
                "Percentage": [
                    comp["hydrophobic_pct"],
                    comp["charged_pct"],
                    comp["polar_pct"],
                ],
            }
        )

        fig_comp = px.bar(
            comp_df,
            x="Group",
            y="Percentage",
            text="Percentage",
            color="Group",
            title="Sequence Residue Composition (%)",
            color_discrete_sequence=[
                "#f59e0b",
                "#3b82f6",
                "#8b5cf6",
            ],
        )

        fig_comp.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
        )

        fig_comp.update_layout(
            showlegend=False,
            yaxis_range=[
                0,
                max(comp_df["Percentage"].max() * 1.25, 10),
            ],
            height=320,
            margin=dict(
                l=20,
                r=20,
                t=45,
                b=20,
            ),
        )

        st.plotly_chart(
            fig_comp,
            width="stretch",
        )

    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    st.markdown("### Interpretation")

    st.write(result.explanation)


# ============================================================
# MODEL INFORMATION PAGE
# ============================================================

def render_model_info_page() -> None:

    st.title("Model Information & Evaluation")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("1. ESM-2 Feature Extraction")

        st.markdown(
            """
            - **What is ESM-2?** Evolutionary Scale Modeling 2 (ESM-2) is a pretrained transformer-based
              protein language model trained via masked language modeling on millions of protein sequences.
            - **Why use it?** Each amino acid is embedded in context of the entire sequence, capturing
              biochemical, secondary-structure, and evolutionary patterns without manual feature engineering.
            - **Pooling & Long Sequences:** Residue token embeddings (excluding `<cls>`, `<eos>`, and `<pad>`)
              are averaged into a fixed-size numerical vector. Proteins exceeding 1,022 residues are split into
              windows and combined via residue-weighted mean pooling (`chunk` strategy).
            """
        )

    with col2:

        st.subheader("2. Support Vector Machine (SVM) & Calibration")

        st.markdown(
            """
            - **Feature Scaling:** Embeddings are standardized with `StandardScaler` inside the scikit-learn
              pipeline so no embedding dimension dominates distance/margin calculations.
            - **SVM Classifier:** Learns an optimal separating hyperplane between Soluble and Insoluble
              proteins using training data only, with hyperparameters tuned strictly on the validation split.
            - **Calibrated Probabilities:** Raw SVM decision margins are converted into probabilities via
              cross-validated **Platt scaling** (`CalibratedClassifierCV` with `method='sigmoid'`).
              Confidence reflects statistical agreement with training patterns, not biological certainty.
            """
        )

    st.markdown("---")
    st.subheader("3. Actual Model Evaluation Metrics")

    metrics = load_json_if_exists(str(TRAINING_METRICS_PATH))

    if not metrics:

        st.warning(
            "Evaluation metrics file (`outputs/reports/evaluation_metrics.json`) was not found. "
            "Run `python scripts/train_model.py` to generate actual model results."
        )

        return

    fc = metrics.get("feature_config", {})

    st.info(
        f"**Selected Model:** `{metrics.get('selected_model_description')}` | "
        f"**Calibration:** `{metrics.get('calibration_method')}` | "
        f"**ESM-2:** `{fc.get('model_name')}` "
        f"({fc.get('embedding_dim')}-dim, `{fc.get('long_seq_strategy')}`)"
    )

    vm = metrics["validation_metrics"]
    tm = metrics["test_metrics"]

    tab_test, tab_valid, tab_search = st.tabs(
        [
            "Test Set Results (Untouched)",
            "Validation Set Results",
            "Validation Hyperparameter Search",
        ]
    )

    with tab_test:

        c1, c2, c3, c4, c5, c6 = st.columns(6)

        c1.metric("Samples", f"{tm['n_samples']:,}")
        c2.metric("Accuracy", f"{tm['accuracy'] * 100:.2f}%")
        c3.metric("Precision", f"{tm['precision']:.4f}")
        c4.metric("Recall", f"{tm['recall']:.4f}")
        c5.metric("F1-score", f"{tm['f1_score']:.4f}")

        c6.metric(
            "ROC-AUC",
            f"{tm['roc_auc']:.4f}"
            if tm.get("roc_auc") is not None
            else "N/A",
        )

        st.code(
            tm.get("classification_report_text", ""),
            language="text",
        )

    with tab_valid:

        c1, c2, c3, c4, c5, c6 = st.columns(6)

        c1.metric("Samples", f"{vm['n_samples']:,}")
        c2.metric("Accuracy", f"{vm['accuracy'] * 100:.2f}%")
        c3.metric("Precision", f"{vm['precision']:.4f}")
        c4.metric("Recall", f"{vm['recall']:.4f}")
        c5.metric("F1-score", f"{vm['f1_score']:.4f}")

        c6.metric(
            "ROC-AUC",
            f"{vm['roc_auc']:.4f}"
            if vm.get("roc_auc") is not None
            else "N/A",
        )

        st.code(
            vm.get("classification_report_text", ""),
            language="text",
        )

    with tab_search:

        search_rows = metrics.get(
            "validation_search_results",
            [],
        )

        if search_rows:

            st.dataframe(
                pd.DataFrame(search_rows),
                width="stretch",
                hide_index=True,
            )

    st.markdown("---")
    st.subheader("4. Confusion Matrix & Performance Graphs")

    graph_specs = [
        ("confusion_matrix.png", "Test Set Confusion Matrix"),
        ("roc_curve.png", "ROC Curve"),
        ("precision_recall_curve.png", "Precision-Recall Curve"),
        ("calibration_curve.png", "Probability Calibration Curve"),
        ("class_distribution.png", "Dataset Class Distribution"),
    ]

    available_graphs = [
        (GRAPHS_DIR / fn, title)
        for fn, title in graph_specs
        if (GRAPHS_DIR / fn).exists()
    ]

    if not available_graphs:

        st.info(
            "No evaluation graphs found yet in `outputs/graphs/`."
        )

    else:

        for idx in range(
            0,
            len(available_graphs),
            2,
        ):

            cols = st.columns(2)

            for col_idx, (gpath, gtitle) in enumerate(
                available_graphs[idx:idx + 2]
            ):

                with cols[col_idx]:

                    st.image(
                        str(gpath),
                        caption=gtitle,
                        width="stretch",
                    )


# ============================================================
# ABOUT PROJECT PAGE
# ============================================================

def render_about_page() -> None:

    st.title("About Project")

    st.subheader("Project Overview")

    st.write(
        "**Manufacturability – Protein Solubility Prediction Using Artificial Intelligence and Machine Learning** "
        "is a bioinformatics and machine learning system designed to estimate protein solubility directly "
        "from primary amino acid sequences prior to wet-lab synthesis."
    )

    st.subheader("End-to-End Workflow")

    st.markdown(
        """
        1. **Dataset Validation & Cleaning (`prepare_data.py`):** Loads `train.csv`, `valid.csv`, and `test.csv`,
           verifies schema (`label`, `aa_seq`), removes invalid or duplicate rows, and enforces zero overlap
           between training, validation, and testing splits.
        2. **ESM-2 Feature Extraction (`feature_extraction.py`):** Converts variable-length protein sequences
           into fixed-length contextual numerical embeddings using a pretrained ESM-2 protein language model,
           caching embeddings to disk for fast reuse.
        3. **SVM Training & Calibration (`model_training.py`):** Scales embeddings with `StandardScaler`,
           tunes SVM hyperparameters on the validation split, and calibrates probabilities via Platt scaling
           using cross-validation on the training set.
        4. **Unbiased Final Evaluation (`evaluation.py`):** Evaluates the selected calibrated model once on
           the untouched test split and generates metrics and diagnostic plots.
        5. **Interactive Web Application (`app.py`):** Loads the saved model artifacts directly for real-time
           inference without retraining.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Applications")

        st.markdown(
            """
            - **Biopharmaceutical Screening:** Prioritize soluble protein candidates before cloning and expression.
            - **Enzyme Engineering:** Filter mutant libraries for manufacturability.
            - **Academic & Structural Biology:** Reduce trial-and-error in recombinant expression workflows.
            """
        )

    with col2:

        st.subheader("Limitations")

        st.markdown(
            """
            - **Sequence-Only Context:** Does not account for expression host (*E. coli* vs yeast/CHO),
              temperature, pH, buffer composition, or chaperone co-expression.
            - **No Explicit 3D Structure:** Relies solely on representations learned from sequence context.
            - **Statistical Confidence:** Calibrated probability scores summarize historical dataset patterns
              and do not guarantee experimental solubility.
            """
        )


# ============================================================
# MAIN APPLICATION
# ============================================================

def main() -> None:

    page = render_sidebar()

    if page == "Home":

        render_home_page()

    elif page == "Protein Prediction":

        render_prediction_page()

    elif page == "Model Information":

        render_model_info_page()

    elif page == "About Project":

        render_about_page()


if __name__ == "__main__":
    main()
