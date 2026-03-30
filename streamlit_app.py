# streamlit_app.py
import streamlit as st
import os
import tempfile
import pandas as pd
import traceback
from glob import glob
from io import BytesIO

# Try importing individual pipeline nodes from app.py
try:
    from app import (
        data_loader_node,
        preprocess_data_node,
        data_analysis_node,
        visualization_node,
        decision_agent,
        classification_node,
        regression_node,
        anomaly_detection_node,
        time_series_node,
        forecasting_node,
        deployment_node,
    )
    HAS_NODE_FUNCS = True
except ImportError:
    HAS_NODE_FUNCS = False

# Fallback import for your current app.py backend
try:
    from app import app as backend_app
except ImportError:
    backend_app = None

st.set_page_config(page_title="Agentic ML App", layout="wide", initial_sidebar_state="collapsed")
st.title("🤖 Agentic ML — Workflow UI")

# ---------------------------
# Persistent State (Only init once)
# ---------------------------
if "state" not in st.session_state:
    st.session_state.state = {}
if "df" not in st.session_state:
    st.session_state.df = None
if "results" not in st.session_state:
    st.session_state.results = {}
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

# ---------------------------
# File Upload & Target Select
# ---------------------------
st.markdown("## 📥 Upload & Configure")

uploaded_file = st.file_uploader(
    "Upload Dataset (CSV / XLSX)", 
    type=["csv", "xlsx"], 
    key="file_upload"
)

# Save file in session_state for persistence
if uploaded_file and st.session_state.uploaded_file is None:
    st.session_state.uploaded_file = uploaded_file
    temp_fp = os.path.join(tempfile.gettempdir(), uploaded_file.name)
    with open(temp_fp, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Load file for feature selection
    try:
        if uploaded_file.name.endswith(".csv"):
            st.session_state.df = pd.read_csv(temp_fp)
        else:
            st.session_state.df = pd.read_excel(temp_fp)
    except Exception as e:
        st.error(f"Error reading file: {e}")

if st.session_state.df is not None:
    target_column = st.selectbox("🎯 Select Target Column", st.session_state.df.columns, key="target_column")
else:
    target_column = st.text_input("🎯 Target Column", value="target", key="target_column_text")

task_type_display = st.selectbox(
    "📊 Task Type",
    ["Classification", "Regression", "Anomaly Detection", "Time Series", "Time Series Forecasting", "Deep Learning"],
    key="task_type"
)

custom_preprocessing_prompt = st.text_area("🧹 Custom Preprocessing Prompt", key="custom_preprocessing")
custom_analysis_prompt = st.text_area("📈 Custom Analysis Prompt", key="custom_analysis")
custom_visualization_prompt = st.text_area("📊 Custom Visualization Prompt", key="custom_visualization")
custom_decision_prompt = st.text_area("🧠 Custom Decision Prompt", key="custom_decision")
custom_model_building_prompt = st.text_area("⚙️ Custom Model Building Prompt", key="custom_model_building")

col1, col2 = st.columns(2)
run_button = col1.button("🚀 Run Pipeline")
clear_button = col2.button("🧹 Clear All Data")

if clear_button:
    st.session_state.clear()
    st.rerun()

# ---------------------------
# Helper Functions
# ---------------------------
def save_temp_file(uploaded):
    
    
    suffix = os.path.splitext(uploaded.name)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        return tmp.name

# ---------------------------
# Progress Placeholders
# ---------------------------
progress_placeholder = st.empty()
status_placeholder = st.empty()

# ---------------------------
# Run Pipeline
# ---------------------------
if run_button and st.session_state.uploaded_file:
    temp_fp = save_temp_file(st.session_state.uploaded_file)
    inputs = {
        "file_path": temp_fp,
        "target_column": target_column.strip(),
        "task_type": task_type_display,
        "custom_preprocessing_prompt": custom_preprocessing_prompt,
        "custom_analysis_prompt": custom_analysis_prompt,
        "custom_visualization_prompt": custom_visualization_prompt,
        "custom_decision_prompt": custom_decision_prompt,
        "custom_model_building_prompt": custom_model_building_prompt,
    }

    progress = progress_placeholder.progress(0)
    status = status_placeholder.text("Starting...")

    try:
        # Step 1: Load Data
        status.text("Step 1/7 — Loading dataset")
        progress.progress(1/7)
        if HAS_NODE_FUNCS:
            state = inputs.copy()
            loader_out = data_loader_node(state)
            state.update(loader_out)
            df = state.get("df")
        elif backend_app:
            backend_out = backend_app.invoke(inputs)
            df = backend_out.get("df")
            state = backend_out
        else:
            raise RuntimeError("No backend available.")

        st.session_state.df = df

        if isinstance(df, pd.DataFrame):
            st.subheader("📄 Dataset Preview")
            st.dataframe(df.head(5), use_container_width=True)

        # Step 2: Preprocessing
        status.text("Step 2/7 — Preprocessing")
        progress.progress(2/7)
        if HAS_NODE_FUNCS:
            preprocess_out = preprocess_data_node(state)
            state.update(preprocess_out)

        # Step 3: Analysis
        status.text("Step 3/7 — Analysis")
        progress.progress(3/7)
        if HAS_NODE_FUNCS:
            analysis_out = data_analysis_node(state)
            state.update(analysis_out)

        # Step 4: Visualization (dashboard.png)
        status.text("Step 4/7 — Visualization")
        progress.progress(4/7)
        if HAS_NODE_FUNCS:
            vis_out = visualization_node(state)
            state.update(vis_out)
            plots_path = os.path.join(os.getcwd(), "plots", "dashboard.png")
            if os.path.exists(plots_path):
                st.subheader("📊 Generated Visualizations")
                st.image(plots_path, use_container_width=True)
        
        # Step 5: Decision
        status.text("Step 5/7 — Decision Agent")
        progress.progress(5/7)
        if HAS_NODE_FUNCS:
            decision_out = decision_agent(state)
            state.update(decision_out)

        # Step 6: Model
        status.text("Step 6/7 — Model Training & Results")
        progress.progress(6/7)
        if HAS_NODE_FUNCS:
            task = state.get("task_type", task_type_display).lower()
            if task == "classification":
                model_out = classification_node(state)
            elif task == "regression":
                model_out = regression_node(state)
            elif task == "anomaly_detection":
                model_out = anomaly_detection_node(state)
            elif task == "time_series":
                model_out = time_series_node(state)
            elif task == "time_series_forecasting":
                model_out = forecasting_node(state)
            else:
                model_out = {}
            state.update(model_out)

        # Optional Step 7: Deployment
        status.text("Step 7/7 — Deployment Code Generation")
        progress.progress(7/7)
        if HAS_NODE_FUNCS:
            deployment_out = deployment_node(state)
            state.update(deployment_out)

        # Save results in session_state
        st.session_state.results = {
            "preprocessing_summary": state.get("preprocessing_summary", ""),
            "analysis_summary": state.get("analysis_summary", ""),
            "model_summary": state.get("model_summary", ""),
            "predictions_file": state.get("predictions_file", ""),
            "preprocessed_file": state.get("preprocessed_file", ""),
            "model_file_pkl": state.get("model_file_pkl", ""),
            "model_file_joblib": state.get("model_file_joblib", ""),
            "model_file_h5": state.get("model_file_h5", ""),
            "model_file_pt": state.get("model_file_pt", ""),
            "model_file_pth": state.get("model_file_pth", ""),
            "preprocessing_code": state.get("preprocessing_code", ""),
            "analysis_code": state.get("analysis_code", ""),
            "visualization_code": state.get("visualization_code", ""),
            "deep_learning_code": state.get("deep_learning_code", ""),
            "time_series_code": state.get("time_series_code", ""),
            "forecasting_code": state.get("forecasting_code", ""),
            "classification_code": state.get("classification_code", ""),
            "regression_code": state.get("regression_code", ""),
            "anomaly_detection_code": state.get("anomaly_detection_code", ""),
            "deployment_code": state.get("deployment_code", ""),
        }

        progress_placeholder.empty()
        status_placeholder.empty()
        st.success("Pipeline Completed!")

    except Exception:
        progress_placeholder.empty()
        status_placeholder.empty()
        st.error("Pipeline failed.")
        st.exception(traceback.format_exc())

# ---------------------------
# Display Results (Persistent)
# ---------------------------
if st.session_state.results:
    st.markdown("---")
    st.subheader("✅ Step Summaries")
    st.write("### 🧹 Preprocessing Summary")
    st.text(st.session_state.results["preprocessing_summary"])
    st.write("### 📈 Analysis Summary")
    st.text(st.session_state.results["analysis_summary"])
    st.write("### 🤖 Model Summary")
    st.text(st.session_state.results["model_summary"])

    # Download Buttons
    st.markdown("### 📥 Downloads")
    if st.session_state.results["predictions_file"]:
        with open(st.session_state.results["predictions_file"], "rb") as f:
            st.download_button("Download Predictions CSV", f, file_name="predictions.csv", key="download_predictions")

    if st.session_state.results["preprocessed_file"]:
        with open(st.session_state.results["preprocessed_file"], "rb") as f:
            st.download_button("Download Preprocessed Data", f, file_name="preprocessed_data.csv", key="download_preprocessed")

    # All-in-one Summary Report
    all_summary = "\n\n".join([
        "🧹 Preprocessing Summary:\n" + st.session_state.results["preprocessing_summary"],
        "📈 Analysis Summary:\n" + st.session_state.results["analysis_summary"],
        "🤖 Model Summary:\n" + st.session_state.results["model_summary"]
    ])
    summary_bytes = BytesIO(all_summary.encode("utf-8"))
    st.download_button("📄 Download All-in-One Summary Report", summary_bytes, file_name="summary_report.txt", key="download_summary")

    if st.session_state.results.get("model_file_pkl"):
        with open(st.session_state.results["model_file_pkl"], "rb") as f:
            st.download_button(
                "Download Model (Pickle)",
                f,
                file_name="trained_model.pkl",
                key="download_model_pkl"
            )

    if st.session_state.results.get("model_file_joblib"):
        with open(st.session_state.results["model_file_joblib"], "rb") as f:
            st.download_button(
                "Download Model (Joblib)",
                f,
                file_name="trained_model.joblib",
                key="download_model_joblib"
            )

    if st.session_state.results.get("model_file_h5"):
        with open(st.session_state.results["model_file_h5"], "rb") as f:
            st.download_button(
                "Download Model (H5)",
                f,
                file_name="trained_model.h5",
                key="download_model_h5"
            )
    if st.session_state.results.get("model_file_pt"):
        with open(st.session_state.results["model_file_pt"], "rb") as f:
            st.download_button(
                "Download Model (PT)",
                f,
                file_name="trained_model.pt",
                key="download_model_pt"
            )
    if st.session_state.results.get("model_file_pth"):
        with open(st.session_state.results["model_file_pth"], "rb") as f:
            st.download_button(
                "Download Model (PTH)",
                f,
                file_name="trained_model.pth",
                key="download_model_pth"
            )

    if "preprocessing_code" in st.session_state.results:
        code_text = st.session_state.results["preprocessing_code"]

        if code_text:  # only run if it's not None or empty
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Preprocessing Code",
                data=code_bytes,
                file_name="preprocessing_code.py",
                mime="text/x-python",
                key="download_preprocessing_code"
            )
        else:
            st.warning("⚠️ No preprocessing code was generated yet.")
    
    if "analysis_code" in st.session_state.results:
        code_text = st.session_state.results["analysis_code"]

        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Analysis Code",
                data=code_bytes,
                file_name="analysis_code.py",
                mime="text/x-python",
                key="download_analysis_code"
            )
        else:
            st.warning("⚠️ No analysis code was generated yet.")

    if "visualization_code" in st.session_state.results:
        code_text = st.session_state.results["visualization_code"]

        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Visualization Code",
                data=code_bytes,
                file_name="visualization_code.py",
                mime="text/x-python",
                key="download_visualization_code"
            )
        else:
            st.warning("⚠️ No visualization code was generated yet.")

    if "deep_learning_code" in st.session_state.results:
        code_text = st.session_state.results["deep_learning_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Deep Learning Code",
                data=code_bytes,
                file_name="deep_learning_code.py",
                mime="text/x-python",
                key="download_deep_learning_code"
            )
        else:
            st.warning("⚠️ No deep learning code was generated yet.")
    
    if "time_series_code" in st.session_state.results:
        code_text = st.session_state.results["time_series_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Time Series Code",
                data=code_bytes,
                file_name="time_series_code.py",
                mime="text/x-python",
                key="download_time_series_code"
            )
        else:
            st.warning("⚠️ No time series code was generated yet.")
    
    if "forecasting_code" in st.session_state.results:
        code_text = st.session_state.results["forecasting_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Forecasting Code",
                data=code_bytes,
                file_name="forecasting_code.py",
                mime="text/x-python",
                key="download_forecasting_code"
            )
        else:
            st.warning("⚠️ No forecasting code was generated yet.")
    
    if "classification_code" in st.session_state.results:
        code_text = st.session_state.results["classification_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Classification Code",
                data=code_bytes,
                file_name="classification_code.py",
                mime="text/x-python",
                key="download_classification_code"
            )
        else:
            st.warning("⚠️ No classification code was generated yet.")
    
    if "regression_code" in st.session_state.results:
        code_text = st.session_state.results["regression_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Regression Code",
                data=code_bytes,
                file_name="regression_code.py",
                mime="text/x-python",
                key="download_regression_code"
            )
        else:
            st.warning("⚠️ No regression code was generated yet.")
    
    if "anomaly_detection_code" in st.session_state.results:
        code_text = st.session_state.results["anomaly_detection_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Anomaly Detection Code",
                data=code_bytes,
                file_name="anomaly_detection_code.py",
                mime="text/x-python",
                key="download_anomaly_detection_code"
            )
        else:
            st.warning("⚠️ No anomaly detection code was generated yet.")

    
    if "deployment_code" in st.session_state.results:
        code_text = st.session_state.results["deployment_code"]
        if code_text:
            # Show code on screen
            st.code(code_text, language="python")

            # Allow download as .py
            code_bytes = BytesIO(code_text.encode("utf-8"))
            st.download_button(
                "⬇️ Download Deployment Code",
                data=code_bytes,
                file_name="deployment_code.py",
                mime="text/x-python",
                key="download_deployment_code"
            )
        else:
            st.warning("⚠️ No deployment code was generated yet.")




