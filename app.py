"""
Credit Card Fraud Detection System — Streamlit Demo App
Matches Section 6.2 Screens (Transaction Input, Prediction Result,
Model Comparison, and Sample Test Cases) using saved training artifacts.
"""

import os
import joblib
import pandas as pd
import streamlit as st

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "best_model.joblib")
METRICS_PATH = os.path.join(ARTIFACT_DIR, "model_comparison.csv")
SAMPLES_PATH = os.path.join(ARTIFACT_DIR, "demo_test_samples.csv")

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    layout="wide",
)

# Header styled to match report mockups
st.markdown(
    """
    <div style="background-color:#1E355E; padding:20px 26px; border-radius:6px; margin-bottom:20px;">
        <h2 style="color:white; margin:0; letter-spacing:0.5px;">CREDIT CARD FRAUD DETECTION SYSTEM</h2>
        <p style="color:#DCE6F2; margin:4px 0 0 0; font-size:14px;">
            Machine Learning &bull; Transaction Risk Analysis
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metrics_df = pd.read_csv(METRICS_PATH)
    samples_df = pd.read_csv(SAMPLES_PATH)
    return model, metrics_df, samples_df


if not (os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH) and os.path.exists(SAMPLES_PATH)):
    st.error(
        "Missing files in `./artifacts/`. Run the training script first to generate "
        "`best_model.joblib`, `model_comparison.csv`, and `demo_test_samples.csv`."
    )
    st.stop()

model, metrics_df, samples_df = load_artifacts()

tab_predict, tab_compare, tab_samples = st.tabs(
    ["Transaction Check", "Model Performance Comparison", "Sample Transaction Test Cases"]
)

# ---------------------------------------------------------
# TAB 1: Transaction Input & Prediction Result (Screens 1 & 2)
# ---------------------------------------------------------
with tab_predict:
    st.subheader("TRANSACTION INPUT")

    # Quick-fill selector so V1-V28 do not need to be typed manually during live demo
    sample_labels = ["Manual Entry (Default Zeros)"] + [
        f"Sample #{i + 1} — Amount: ${row['Amount']:.2f} "
        f"({'Fraud' if row['Actual_Class'] == 1 else 'Legitimate'})"
        for i, row in samples_df.iterrows()
    ]
    selected_preset = st.selectbox("Load Test Preset (Optional)", sample_labels)

    if selected_preset == "Manual Entry (Default Zeros)":
        default_vals = {col: 0.0 for col in FEATURE_COLS}
        default_vals["Amount"] = 120.50
        default_vals["Time"] = 45000.0
    else:
        preset_idx = sample_labels.index(selected_preset) - 1
        default_vals = samples_df.iloc[preset_idx][FEATURE_COLS].to_dict()

    col_input, col_result = st.columns([1.3, 1], gap="large")

    with col_input:
        amount = st.number_input(
            "Transaction Amount ($)",
            min_value=0.0,
            value=float(default_vals["Amount"]),
            step=1.0,
            format="%.2f",
        )
        time_val = st.number_input(
            "Time (seconds elapsed since first transaction)",
            min_value=0.0,
            value=float(default_vals["Time"]),
            step=100.0,
            format="%.1f",
        )

        v_default_str = ", ".join(f"{default_vals[f'V{i}']:.4f}" for i in range(1, 29))
        v_raw = st.text_area(
            "V1 – V28 Feature Values (28 comma-separated numbers)",
            value=v_default_str,
            height=110,
        )

        check_clicked = st.button("CHECK TRANSACTION", type="primary", use_container_width=True)

    with col_result:
        st.markdown("#### PREDICTION RESULT")
        result_box = st.container(border=True)

        if check_clicked:
            try:
                v_list = [float(x.strip()) for x in v_raw.split(",") if x.strip() != ""]
                if len(v_list) != 28:
                    result_box.error(f"Expected 28 values for V1–V28, but received {len(v_list)}.")
                else:
                    row_dict = {"Time": time_val, "Amount": amount}
                    for i, val in enumerate(v_list, start=1):
                        row_dict[f"V{i}"] = val

                    input_df = pd.DataFrame([row_dict])[FEATURE_COLS]
                    pred_class = int(model.predict(input_df)[0])
                    fraud_prob = float(model.predict_proba(input_df)[0][1])

                    if pred_class == 1:
                        result_box.markdown(
                            f"""
                            <div style="text-align:center; padding:28px 10px;">
                                <h2 style="color:#D9534F; margin-bottom:8px;">FRAUDULENT (1)</h2>
                                <p style="font-size:16px; color:#333;">Fraud Risk Score: <b>{fraud_prob:.2%}</b></p>
                                <p style="font-size:13px; color:#666;">Flagged for analyst review</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        result_box.markdown(
                            f"""
                            <div style="text-align:center; padding:28px 10px;">
                                <h2 style="color:#2E7D32; margin-bottom:8px;">LEGITIMATE (0)</h2>
                                <p style="font-size:16px; color:#333;">Fraud Risk Score: <b>{fraud_prob:.2%}</b></p>
                                <p style="font-size:13px; color:#666;">Normal transaction pattern</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            except ValueError:
                result_box.error("Invalid input: ensure V1–V28 contains only comma-separated numbers.")
        else:
            result_box.markdown(
                """
                <div style="text-align:center; padding:36px 10px; color:#666;">
                    <h4>No prediction yet</h4>
                    <p style="font-size:13px;">Enter or load transaction details and click <b>CHECK TRANSACTION</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------
# TAB 2: Model Performance Comparison (Screen 3)
# ---------------------------------------------------------
with tab_compare:
    st.subheader("MODEL PERFORMANCE COMPARISON (HELD-OUT TEST SET)")
    st.dataframe(
        metrics_df.style.highlight_max(
            subset=["Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"],
            color="#141514",
        ).format(
            {
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "PR-AUC": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------
# TAB 3: Sample Transaction Test Cases (Screen 4)
# ---------------------------------------------------------
with tab_samples:
    st.subheader("SAMPLE TRANSACTION TEST CASES")

    X_samples = samples_df[FEATURE_COLS]
    preds = model.predict(X_samples)
    probs = model.predict_proba(X_samples)[:, 1]

    display_df = pd.DataFrame(
        {
            "Case": range(1, len(samples_df) + 1),
            "Time (s)": samples_df["Time"].round(1),
            "Transaction Amount ($)": samples_df["Amount"].map(lambda x: f"{x:,.2f}"),
            "Actual Class": samples_df["Actual_Class"].map({0: "Legitimate (0)", 1: "Fraudulent (1)"}),
            "Model Prediction": pd.Series(preds).map({0: "Legitimate (0)", 1: "Fraudulent (1)"}),
            "Fraud Risk Score": [f"{p:.2%}" for p in probs],
        }
    )

    st.dataframe(display_df, use_container_width=True, hide_index=True)