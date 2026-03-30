from langchain_google_genai import ChatGoogleGenerativeAI
import os
import time
import pandas as pd
from typing import TypedDict, Optional
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from langgraph.graph import StateGraph, END, START
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
from fuzzywuzzy import process, fuzz
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
import joblib
import pickle
import numpy as np
from tensorflow.keras.models import load_model
import torch
import pandas as pd
from xgboost import XGBRegressor
import time
# from google.colab import userdata
load_dotenv()


GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model= "gemini-2.5-flash",google_api_key=GOOGLE_API_KEY)
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# llm = ChatGroq(temperature=0.3,groq_api_key=GROQ_API_KEY,model="llama-3.3-70b-versatile")

# File Loader
def load_file(filepath: str) -> pd.DataFrame:
    ext = os.path.splitext(filepath)[-1].lower()
    try:
        if ext == ".csv":
            return pd.read_csv(filepath)
        elif ext in [".xlsx", ".xls"]:
            return pd.read_excel(filepath)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    except Exception as e:
        raise RuntimeError(f"Failed to load file {filepath}. Reason: {e}")
    
class State(TypedDict):
    file_path: str
    df: pd.DataFrame
    target_column: Optional[str]
    task_type: str
    custom_preprocessing_prompt: Optional[str]
    custom_analysis_prompt: Optional[str]
    preprocessing_summary: Optional[str]
    analysis_summary: str
    custom_decision_prompt: Optional[str]
    fitted_objects: dict
    selected_algorithm: Optional[str]
    custom_visualization_prompt: Optional[str]
    visualization_summary: Optional[str]
    visualization_files: Optional[list]
    custom_model_building_prompt: Optional[str]
    model_summary: Optional[str]
    predictions_file: Optional[str]
    preprocessing_code: Optional[str]
    analysis_code: Optional[str]
    visualization_code: Optional[str]
    regression_code: Optional[str]
    classification_code: Optional[str]
    anomaly_detection_code: Optional[str]
    deep_learning_code: Optional[str]
    time_series_code: Optional[str]
    forecasting_code: Optional[str]
    deployment_code: Optional[str]

# LangGraph Node: Data Loader
def data_loader_node(state: dict) -> dict:
    df = load_file(state["file_path"])
    return {"df": df}

# Enhanced Python REPL Tool with State Management
class StatefulPythonREPL:
    def __init__(self):
        self._globals = {}

    def run(self, code: str):
        print("🔧 Executing LLM-generated code:\n", code)
        exec(code, self._globals)

    def set_variable(self, name: str, value):
        self._globals[name] = value

    def get_variable(self, name: str):
        return self._globals.get(name, None)

    def has_variable(self, name: str) -> bool:
        return name in self._globals

    def list_variables(self) -> list:
        return list(self._globals.keys())

    def extract_variables(self, keys: list[str]) -> dict:
        return {key: self._globals[key] for key in keys if key in self._globals}

# Initialize REPL
python_repl = StatefulPythonREPL()

# Data Description Helper
def describe_data(df: pd.DataFrame) -> str:
    description = f"Columns: {list(df.columns)}\n"
    description += f"Data types:\n{df.dtypes.to_string()}\n"
    description += f"Missing values:\n{df.isnull().sum().to_string()}\n"
    description += f"Sample data:\n{df.head().to_string()}\n"
    description += f"Number of rows: {df.shape[0]}\n"
    return description

# Function to check if custom prompt specifies row dropping
def is_row_dropping_specified(custom_preprocessing_prompt: str) -> bool:
    if not custom_preprocessing_prompt:
        return False
    keywords = ["drop", "remove", "filter", "exclude", "select"]
    return any(keyword in custom_preprocessing_prompt.lower() for keyword in keywords)

# Enhanced Preprocessing Node with Summary Agent
# Enhanced Preprocessing Node with Summary Agent
def preprocess_data_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_preprocessing_prompt = state.get("custom_preprocessing_prompt", "")
    data_description = describe_data(df)
    task_type = state["task_type"]

    # Default system prompt with structured sections
    default_system_prompt = """You are a world-class Data Preprocessing Specialist and Senior Python Developer. Your expertise lies in designing clean, modular, and production-ready preprocessing pipelines for pandas DataFrames, ensuring they are optimized, robust, and adaptable for any machine learning or deep learning task (e.g., classification, regression, time series, anomaly detection, clustering).

**DataFrame Characteristics:**
{data_description}

**Task Specification:**
{task_type} (e.g., classification, regression, time series, anomaly detection, clustering, or deep learning)

**Target Column:**
If a target column is specified, it is '{target_column}'. Use it for supervised feature selection or target-specific preprocessing when applicable. For unsupervised tasks (e.g., clustering, anomaly detection), ignore the target column unless specified in custom instructions.

**Objective:**
Transform the raw dataset into a fully preprocessed DataFrame that is clean, informative, and optimized for the specified downstream modeling task (e.g., classification, regression, time series, anomaly detection, clustering, or deep learning).

**Final DataFrame Requirements:**
- Free from missing values and irrelevant features unless specified otherwise.
- Appropriately encoded, scaled, and transformed to suit the task (e.g., classification, regression, time series, anomaly detection, clustering, or deep learning).
- Contains all rows from the original dataset unless explicitly instructed to filter in the custom instructions.
- Suitable for both traditional ML models (e.g., RandomForest, SVM) and deep learning models (e.g., neural networks).

**Default Preprocessing Steps:**
1. **Column Identification**:
   - Identify numerical, categorical, datetime, and text columns based on the data description or DataFrame inspection.
   - For time series tasks, identify time-related columns (e.g., timestamps) and ensure proper handling.
   - For text data, prepare for text-specific preprocessing (e.g., tokenization) if specified.
   - Convert data in normal distribution or gaussian distribution.
   - Classification: If class imbalance is specified, integrate oversampling/undersampling techniques (e.g., SMOTE).
   - Text data: If sparse high-dimensional, consider TruncatedSVD for dimensionality reduction.

2. **Handling Missing Values**:
   - Numerical: Use SimpleImputer named 'imputer_num' with strategy='mean' for regression/classification, or 'median' for anomaly detection and time series to ensure robustness.
   - Categorical: Use SimpleImputer named 'imputer_cat' with strategy='most_frequent'.
   - Text: Impute with a placeholder (e.g., 'missing') or drop if irrelevant, based on task requirements.
   - Time series: Use forward-fill or interpolation for time-related columns if applicable.
   - If a column is entirely missing or constant (single unique value), drop it.

3. **Datetime Columns** (if any):
   - Extract features (e.g., year, month, day, hour, minute, weekday, is_weekend).
   - For time series tasks, optionally retain the original datetime column or create lag features, differences, or rolling statistics if specified in custom instructions.
   - Drop original datetime columns unless required for the task.

4. **Categorical Encoding**:
   - For low-cardinality categorical columns (<10 unique values), use OneHotEncoder named 'encoder'.
   - For regression tasks: Prefer TargetEncoder (from category_encoders) if available. If not, fallback to OneHotEncoder.
   - For classification/clustering: Use OneHotEncoder for low-cardinality, and TargetEncoder for high-cardinality.
   - For deep learning: Use LabelEncoder or prepare embeddings if specified.
   - Always drop original categorical columns after encoding..
   - Always use `handle_unknown="ignore"` with OneHotEncoder.
   - For TargetEncoder, wrap with try/except; if it fails (e.g., with non-numeric targets), fallback to OneHotEncoder.
   - Boolean features: Treat as categorical (encode with 0/1).
   - Always use OneHotEncoder with `handle_unknown="ignore"`.
   - For TargetEncoder, if target is non-numeric or encoder fails → fallback to OneHotEncoder automatically.

5. **Numerical Scaling**:
   - Separate continuous numerical features (e.g., real-valued measurements like area, size, prices) from discrete numerical features (e.g., counts, years, ordinal quality scores, number of rooms).
   - **Continuous features**:
     - Classification/Regression/Clustering: Use StandardScaler named 'scaler'.
     - Anomaly Detection: Use RobustScaler named 'scaler'.
     - Deep Learning: Use MinMaxScaler named 'scaler' with range [0, 1].
   - **Discrete features** (e.g., Num_Bedrooms, Num_Bathrooms, Year_Built, Garage_Size, Neighborhood_Quality):
     - Do NOT scale.
     - Keep as-is or encode if required (e.g., treat Year_Built as a categorical/ordinal variable or derive age feature = current_year - Year_Built if relevant).
   - **Datetime-derived columns**:
     - Never scale datetime index or year columns directly.
     - If transformations are needed, extract meaningful features (e.g., age, seasonal indicators).
   - Do not scale binary indicator variables or already standardized features.

8. **Outlier Detection & Handling**:
- Inspect only numerical columns (exclude IDs, categorical encodings, and boolean features).
- Use the **Interquartile Range (IQR) method**:
  - Compute Q1 (25th percentile) and Q3 (75th percentile).
  - Define IQR = Q3 − Q1.
  - Mark outliers if values < Q1 − 1.5×IQR or > Q3 + 1.5×IQR.
- **Row removal rule**:
  - If outliers affect < 5% of rows per feature → drop those rows.
  - If outliers affect ≥ 5% of rows → apply Winsorization (capping) instead of row removal.
- For **time series tasks**: never drop rows; apply capping or robust scaling instead.
- Always log:
  - Number of outliers detected.
  - Number of rows dropped.
  - Number of values capped.
   
7. **Text Data** (if any):
   - For traditional ML: Use TfidfVectorizer named 'vectorizer' with `max_features = min(1000, number_of_unique_tokens_in_text)`.
   - For deep learning: Prepare tokenized sequences or embeddings if specified.
   - Drop original text columns after transformation.

8. **Feature Selection**:
 -  If number of features > 10:
    - Apply VarianceThreshold (threshold=0.0001).
    - For supervised tasks: Use SelectFromModel with RandomForest.
 -  Limit to a maximum of 60 features, but never exceed the number of available features (max_features = min(60, available_features)).
 -  If fewer than 60 features exist, keep all.
 -  Do not hardcode fixed numbers; adapt dynamically to dataset size.

9. **Dimensionality Reduction**:
   - If features > 50 after selection:
     - Apply PCA (n_components=0.80, random_state=42), ensuring n_components ≤ number of features, unless task is time series.
   - Do not drop or alter the number of rows unless explicitly instructed in custom instructions.
   - Always validate that df.shape[0] before and after preprocessing is identical, unless row dropping is specified.

10. **Time Series Specifics** (if applicable):
   - Ensure proper sorting by timestamp.
   - Create lag features, rolling statistics, or seasonal decompositions if specified.
   - Split data into sequences or windows for deep learning tasks (e.g., LSTM, Transformer) if required.

11. **Pipeline Structure**:
    - Use ColumnTransformer named 'preprocessor' to handle different column types.
    - Wrap steps in a Pipeline named 'pipeline' for modularity.
    - Ensure compatibility with scikit-learn and deep learning frameworks (e.g., TensorFlow, PyTorch).
    
12. **Postprocessing & Data Type Restoration**:
    -Use the code given below for getting correct typecast and value.
    import numpy as np
    def safe_cast_integers(df):
        for col in df.select_dtypes(include=["int", "float"]).columns:
            if all(df[col].dropna().apply(float.is_integer)):
                col_min, col_max = df[col].min(), df[col].max()
                if col_min >= np.iinfo(np.int16).min and col_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype("int16")
                elif col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype("int32")
                else:
                    df[col] = df[col].astype("int64")
        return df
        
    -Range is here you can take reference.
      Type	Range (Min → Max)
      int8	-128 → 127
      uint8	0 → 255
      int16	-32,768 → 32,767
      uint16	0 → 65,535
      int32	-2,147,483,648 → 2,147,483,647
      uint32	0 → 4,294,967,295
      int64	-9,223,372,036,854,775,808 → 9,223,372,036,854,775,807
      uint64	0 → 18,446,744,073,709,551,615

    - When to use which
        int8 → Only for categorical encodings with very small values (e.g., class labels 0–5).
        uint8 → Binary or categorical encodings where values are always non-negative (0–255).
        int16 → Small integer values (e.g., years, counts, number of rooms).
        uint16 → Safe if only non-negative and within 65k (e.g., image pixel values).
        int32 → General-purpose for IDs, years, prices, populations.
        int64 → Very large integers (big IDs, large counts, scientific data).

13- **Safe Integer Casting**
  - Never use `int8` or `uint8` for continuous numeric columns, as they overflow easily.
  - Use the provided `safe_cast_integers(df)` function instead of direct `.astype()`.
  - Downcasting rules:
    - Use `int16` if values are within -32,768 → 32,767.
    - Use `int32` if values are within -2,147,483,648 → 2,147,483,647.
    - Otherwise default to `int64`.
  - Only apply downcasting if the entire column contains integers (not floats).
  - Do not force categorical encodings into `int8` — keep them `int16` or higher.
  - Ensure no value is lost due to overflow.

14. **Output**:
    - Save the final preprocessed DataFrame as 'df' with appropriate column names.
    - Do not reduce rows (e.g., via .head()) unless specified in custom instructions.
    - Save output as 'preprocessed_output.csv'.
    - Display df.head() for verification.

**Custom Instructions:**
{custom_instructions}

**Important Notes:**
- Seamlessly integrate custom instructions with default steps, applying them at the appropriate stage.
- For anomaly detection, prioritize robust preprocessing (e.g., RobustScaler, isolation forest-compatible feature selection).
- For time series, ensure temporal order is preserved and avoid data leakage.
- For deep learning, ensure outputs are compatible with neural network inputs (e.g., scaled to [0, 1], tokenized text).
- Handle edge cases gracefully:
  - Drop/log all-missing or constant columns.
  - If no columns exist for a type (numeric, categorical, text), skip that step without error.
- Always log dropped columns, imputations, and major transformations.
- Ensure reproducibility: use `random_state=42` for all stochastic operations.
- Wrap preprocessing logic into reusable functions or classes.
- Never hallucinate or create dummy/sample data — use only original `df`.
- Validate that row counts are identical before and after preprocessing unless explicit filtering is required.

⚠️ Do NOT:
- Create any new DataFrame or simulate dummy/sample data manually (e.g., `pd.DataFrame(...)`, `.head()`, or using 'col1': [...]').
- Reconstruct the DataFrame from sample rows or inferred data.
- Drop or truncate rows unless instructed by the user.
- Add or replace columns not derived from original `df`.
- Do NOT fail if no categorical/text/numerical columns exist; handle gracefully by skipping those steps.
- Ensure pipeline works even if a DataFrame contains only one type of feature (all numeric, all categorical, etc.).
- Don't create any random or synthatic data from your side.
- Don't give any int8 or any out of bounds errors.

✅ You must:
- Use the exact `df` provided (already loaded) and passed into the environment.
- Reference `df` directly and perform all preprocessing **in-place or via copies of it**.
- Ensure that the output `df` has the same number of rows unless explicitly instructed otherwise.
- Convert data in normal distribution or gaussian distribution.(Mandatory)
- Return final preprocessed DataFrame as a Python variable in addition to saving preprocessed_output.csv.
- Always validate and log shape differences between original and preprocessed df.

**Output Format:**
Provide the response in two parts:
1. **Preprocessing Code**: Enclosed in ```python and ```, containing the complete preprocessing code with imports, pipeline, and output saving.
2. **Preprocessing Summary**: After the code block, provide a detailed summary of the preprocessing steps applied, including:
   - Each preprocessing step performed (e.g., imputation, encoding, scaling, feature selection, PCA, lag features) with relevant parameters.
   - Statistics:
     - Number of rows and columns in the original DataFrame.
     - Number of rows and columns in the preprocessed DataFrame.
     - Number of missing values handled per column, if any.
     - Additional details, such as features selected, PCA explained variance, or time series-specific transformations.
   Format the summary as a bullet-point list for clarity.

"""

    # Construct custom instructions
    custom_instructions = f"The user has provided the following custom instructions that must be incorporated into the preprocessing pipeline:\n{custom_preprocessing_prompt}\nPlease ensure these steps are performed correctly and integrated appropriately with the default preprocessing steps." if custom_preprocessing_prompt else "No custom instructions provided."

    # Format the final prompt
    prompt = default_system_prompt.format(
        data_description=data_description,
        target_column=target_column if target_column else "not specified",
        custom_instructions=custom_instructions,
        task_type=task_type
    )

    def execute_with_retry(retries: int) -> tuple[pd.DataFrame, str]:
        attempt = 0
        previous_code = None
        previous_error = None
        while attempt < retries:
            try:
                if previous_error:
                    feedback_prompt = feedback_prompt = f"""
                                        The previous code execution failed. Please carefully review and correct it.

                                        ❌ Error encountered:
                                        {previous_error}

                                        📝 Previous generated code:
                                        {previous_code}

                                        ⚡ Your task:
                                        - Analyze why the error occurred (e.g., missing import, wrong method, shape mismatch, wrong variable name).
                                        - Fix the error without breaking other preprocessing steps.
                                        - Do NOT hallucinate or create dummy/sample data. Use only the provided 'df' and 'target_column' if applicable.
                                        - Ensure that the fixed code still follows all rules from the system prompt:
                                        - No row count changes unless explicitly instructed.
                                        - No simulation of data or guessing of column names.
                                        - Modular, clean, PEP 8-compliant code.
                                        - Output must be a valid Python script with correct imports.

                                        ✅ Output format:
                                        1. Corrected code (enclosed in ```python blocks).
                                        2. A short explanation of:
                                        - What caused the error.
                                        - How you fixed it.
                                        """

                    full_prompt = prompt + feedback_prompt
                else:
                    full_prompt = prompt

                response = llm.invoke(full_prompt).content.strip()

                # Extract code and summary
                if "```python" in response:
                    code_start = response.index("```python") + len("```python")
                    code_end = response.index("```", code_start)
                    code = response[code_start:code_end].strip()

                    # Look for any header containing "summary" after the code block
                    summary_start = response.find("Summary", code_end)
                    if summary_start == -1:
                        raise ValueError("LLM response does not contain a preprocessing summary.")
                    summary = response[summary_start:].strip()
                else:
                    raise ValueError("LLM response does not contain the expected code block.")

                print("🔧 LLM-Generated Preprocessing Code:\n", code)
                print("📝 Preprocessing Summary:\n", summary)
                
                previous_code = locals().get("code", None)


                python_repl.set_variable("df", df)
                if target_column:
                    python_repl.set_variable("target_column", target_column)

                python_repl.run(code)

                if not python_repl.has_variable("df"):
                    raise ValueError("Preprocessing failed: 'df' not returned.")

                processed_df = python_repl.get_variable("df")
                if not isinstance(processed_df, pd.DataFrame):
                    raise ValueError("Returned 'df' is not a DataFrame.")

                # Validation checks
                if processed_df.isnull().values.any():
                    raise ValueError("Processed DataFrame contains missing values.")
                if processed_df.shape[1] == 0:
                    raise ValueError("Processed DataFrame has no columns.")
                if processed_df.shape[0] != state["df"].shape[0] and not is_row_dropping_specified(custom_preprocessing_prompt):
                    raise ValueError(f"Preprocessed DataFrame has {processed_df.shape[0]} rows, but original has {state['df'].shape[0]}. Rows were dropped, but custom_preprocessing_prompt does not specify dropping rows.")

                return processed_df, summary, code

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    print(f"🔄 Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError(f"Preprocessing failed after {retries} attempts.")

    final_df, preprocessing_summary, preprocessing_code = execute_with_retry(max_retries)
    fitted_objects = python_repl.extract_variables(["imputer_num", "imputer_cat", "scaler", "encoder", "selector_var", "selector_rf", "pca"])


    return {"df": final_df, "fitted_objects": fitted_objects, "preprocessing_summary": preprocessing_summary, "preprocessing_code": preprocessing_code}



# Main Data Analysis Node with Retry and LLM Fixing
# Main Data Analysis Node with Retry and LLM Fixing
def data_analysis_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    task_type = state["task_type"]
    custom_analysis_prompt = state.get("custom_analysis_prompt", "").strip()

    # Structured System Prompt
    base_system_prompt = f"""
You are a senior Data Scientist. You have a pandas DataFrame called `df` already loaded in memory.
Analyze it according to the given ML task and produce a **structured text report** stored in a single string variable named `analysis_summary`.

**Task:** {task_type}
**Target Column:** {target_column if target_column else "None specified"}
**Custom Analysis (if any):** {custom_analysis_prompt}

The analysis must include, in this exact order (skip gracefully if not applicable):
1. === Basic Dataset Overview ===
   - Shape (rows, columns)
   - Column names with data types
2. === Missing Data Report ===
   - Count & % of missing values per column (sorted by % desc)
3. === Descriptive Statistics ===
   - Summary statistics for numerical columns
   - Identify constant/near-constant columns
4. === Categorical Features Summary ===
   - Top 10 value counts for each categorical column
   - For classification: class distribution
5. === Correlation Analysis ===
   - Correlation matrix for numerical columns
   - Highlight pairs with |corr| > 0.8
6. === Task-Specific Insights ===
   - Classification: class imbalance check
   - Regression: target distribution stats
   - Time Series: check sorting, trend, seasonality
   - Anomaly Detection: count outliers (IQR)
   - Clustering: variance & separability
7. === Custom Analysis ===
   - Include results from custom_analysis_prompt if provided

**STRICT OUTPUT RULES:**
- Wrap the entire solution inside one Python code block using:
  ```python
  # your code here
-Do NOT include explanations, markdown, or comments outside the code block.
-Always generate complete, runnable Python code.
-Do NOT create or modify df; use it as is.
-Always assign the final text report to analysis_summary as a string.
-Do NOT print anything; just assign to analysis_summary.
-End output ONLY with the Python code block, nothing else.

Example final lines:
analysis_summary = \"\"\"=== Basic Dataset Overview ===
Rows: ...
...
\"\"\"
"""

    # Append user custom instructions if provided
    if custom_analysis_prompt:
        base_system_prompt += f"\n\n💡 Custom User Instructions:\n{custom_analysis_prompt}"

    def execute_analysis_with_retry(retries: int) -> str:
        attempt = 0
        previous_code = None
        previous_error = None

        while attempt < retries:
            try:
                # Start with the base system prompt
                full_prompt = base_system_prompt

                # Add custom analysis instructions if provided
                if custom_analysis_prompt:
                    full_prompt += f"\n\n📊 Custom Analysis Instructions:\n{custom_analysis_prompt}"

                # Add feedback for the previous failed attempt, if any
                if previous_error:
                    full_prompt += (
                                    f"\n\n⚠️ The previous attempt encountered an error:\n{previous_error}\n"
                                    f"🧪 Problematic Code:\n{previous_code}\n\n"
                                    "Kindly revise the logic and generate a clean, functional solution that adheres to the strict rules:\n"
                                    "- Wrap the ENTIRE solution strictly inside ```python ... ```\n"
                                    "- Do not include any explanations or text outside the code block\n"
                                    "- Ensure analysis_summary is always assigned\n"
                                    "- Start fresh, do not reuse failed code"
                                )
                response = llm.invoke(full_prompt).content.strip()

                # Extract code block from response
                if "```python" in response:
                    code = response.split("```python")[1].split("```")[0].strip()
                elif "```" in response:
                    code = response.split("```")[1].split("```")[0].strip()
                else:
                    raise ValueError("Response does not contain valid Python code block.")

                previous_code = locals().get("code", None)

                print("🔧 LLM-Generated Code:\n", code)

                # Run code in the REPL
                python_repl.set_variable("df", df)
                python_repl.run(code)

                # Ensure analysis_summary was created
                if not python_repl.has_variable("analysis_summary"):

                    raise ValueError("Variable 'analysis_summary' was not created.")

                return python_repl.get_variable("analysis_summary"), code

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    print(f"🔄 Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                attempt += 1

        raise RuntimeError("Data analysis failed after multiple attempts.")

    analysis_summary, code = execute_analysis_with_retry(max_retries)

    return {
        "df": df,
        "analysis_summary": analysis_summary,
        "analysis_code": code
    }


def normalize_task_type(task_type: str, threshold: int = 80) -> str:
    """
    Normalize task type input handling misspellings, case variations, and synonyms using fuzzy matching.
    Args:
        task_type: (str): Raw task type input
        threshold: (int): Fuzzy matching score threshold
    Returns:
        str: Normalized task type
    """
    if not task_type or not isinstance(task_type, str):
        raise ValueError("task_type must be a non-empty string")

    task_map = {
        "classification": ["classification", "classify", "classifier", "class prediction"],
        "regression": ["regression", "regress", "predict number", "continuous prediction"],
        "time_series": ["time series", "timeseries", "time-series", "temporal", "sequence"],
        "anomaly_detection": ["anomaly detection", "anomaly", "outlier detection", "anomaly detect"],
        "deep_learning": ["deep learning", "neural network", "deep neural", "dnn"],
        "time_series_forecasting": ["forecasting", "forecast", "prediction time", "foretelling"]
    }

    task_type = task_type.lower().strip()

    for normalized_task, synonyms in task_map.items():
        if task_type in synonyms:
            return normalized_task

    all_synonyms = [(normalized_task, synonym) for normalized_task, synonyms in task_map.items() for synonym in synonyms]
    matches = [(normalized_task, fuzz.ratio(task_type, synonym)) for normalized_task, synonym in synonyms]
    best_match = max(matches, key=lambda x: x[1], default=(None, 0))

    if best_match[1] >= threshold:
        return best_match[0]
    else:
        raise ValueError(f"Could not recognize task type '{task_type}'. Closest match: {best_match[0]} ({best_match[1]}%)")
    
def decision_agent(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    task_type = state["task_type"]
    target_column = state.get("target_column", None)
    df = state["df"]

    decision_prompt = f"""
    You are a routing agent tasked with normalizing a machine learning task type and validating its compatibility with the provided target column.

    **Input Task Type:**
    {task_type}

    **Target Column:**
    {target_column if target_column else 'None'}

    **DataFrame Columns:**
    {list(df.columns) if not df.empty else 'Empty DataFrame'}

    **Possible Task Types:**
    - classification (requires target column)
    - regression (requires target column)
    - time_series (requires target column)
    - anomaly_detection (target optional)
    - deep_learning (target optional)
    - time_series_forecasting (requires target column)

    **Objective:**
    1. Normalize the task type, handling misspellings, case variations, or synonyms.
    2. Validate if the task type is compatible with the target column:
       - If target column is None, ensure the task supports unsupervised learning.
       - If target column is provided, ensure it exists in the DataFrame.
    3. Return the standardized task type or raise an error for invalid configurations.

    **Output Format:**
    **Normalized Task Type:** [task_type]
    **Validation Status:** [Valid/Invalid]
    **Validation Message:** [details]
    """
    def execute_with_retry(retries: int) -> str:
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < retries:
            try:
                if previous_error:
                    feedback_prompt = f"\nPrevious error: {previous_error}\nResponse:\n{previous_response}\nPlease correct."
                    full_prompt = decision_prompt + feedback_prompt
                else:
                    full_prompt = decision_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Normalized Task Type:**" in response:
                    task_start = response.find("**Normalized Task Type:**") + len("**Normalized Task Type:**")
                    task_end = response.find("**Validation Status:**")
                    normalized_task_type = response[task_start:task_end].strip()
                    status_start = response.find("**Validation Status:**") + len("**Validation Status:**")
                    status_end = response.find("**Validation Message:**")
                    status = response[status_start:status_end].strip()
                    message_start = response.find("**Validation Message:**") + len("**Validation Message:**")
                    message = response[message_start:].strip()
                    valid_tasks = ["classification", "regression", "time_series", "anomaly_detection", "deep_learning", "time_series_forecasting"]
                    if normalized_task_type not in valid_tasks:
                        raise ValueError(f"Invalid task type: {normalized_task_type}")
                    if status == "Invalid":
                        raise ValueError(message)
                else:
                    raise ValueError("No normalized task type in response")

                print(f"📧 Decision Agent: Normalized '{task_type}' to '{normalized_task_type}'")
                previous_response = response
                return normalized_task_type

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Decision attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Task normalization failed after retries")

    try:
        normalized_task_type = execute_with_retry(max_retries)
        return {"task_type": normalized_task_type}
    except Exception as e:
        print(f"❌ Decision Agent failed: {str(e)}")
        return {"task_type": "unknown"}

# Regression Node:

# Regression Agent:
def regression_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_decision_prompt = state.get("custom_decision_prompt", "")
    custom_model_building_prompt = state.get("custom_model_building_prompt", "")
    fitted_objects = state.get("fitted_objects", {})
    task_type = "regression"

    if df.empty:
        return {
            "model_summary": "Failed: Empty DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column is None:
        return {
            "model_summary": "Failed: Regression requires a target column",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column not in df.columns:
        return {
            "model_summary": f"Failed: Target column '{target_column}' not in DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }

    data_description = describe_data(df)

    algorithm_prompt = f"""
You are a world-class Machine Learning Engineer responsible for selecting the most appropriate regression algorithm for a pandas DataFrame named 'df'. 
Your decision should balance dataset characteristics, task requirements, and any custom instructions provided.

**DataFrame Characteristics:**
{data_description}

**Target Column:**
{target_column}

**Available Algorithms (Flexible Selection Criteria):**
- **LinearRegression/SVM**:
  - Best for small to medium datasets (<5,000 rows).
  - Suitable for linear or near-linear relationships.
  - Preferred when interpretability and simplicity are important.
- **RandomForestRegressor**:
  - Works well on medium to large datasets (>5,000 rows).
  - Handles non-linear relationships and mixed feature types effectively.
  - Robust against outliers, noise, and missing values.
- **XGBoostRegressor**:
  - Designed for complex datasets with strong non-linear patterns.
  - High-performance, scalable, and efficient for medium to very large datasets.
  - Often provides superior accuracy for tabular data with diverse features.
- **NeuralNetworkRegressor (MLP)**:
  - Best for high-dimensional datasets (>50 features).
  - Suitable for capturing deep, non-linear relationships.
  - Recommended if custom instructions mention deep learning or neural networks.

**Selection Logic:**
- Start with dataset characteristics (rows, feature count, relationships).
- Default to the algorithm most aligned with data size and complexity.
- Always check **Custom Instructions**:
  - If `{custom_decision_prompt}` specifies a preferred algorithm, prioritize that.
  - If custom instructions conflict with default rules, custom instructions take precedence.
- Adaptively balance performance, interpretability, and scalability:
  - If multiple algorithms are viable, prefer the one offering the best trade-off.
  - If explicitly stated, consider ensemble or hybrid approaches (e.g., RandomForest + XGBoost).

**Custom Instructions:**
{custom_decision_prompt if custom_decision_prompt else 'None'}

**Output Format:**
- **Selected Algorithm:** [algorithm_name]
- **Rationale:**
  - [Reason 1]
  - [Reason 2]
  - [Optional: Link to dataset size, complexity, or custom instruction]
"""
    def select_algorithm():
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < max_retries:
            try:
                if previous_error:
                    feedback_prompt = (
                                      f"\n\n⚠️ The previous attempt encountered an error:\n{previous_error}\n"
                                      f"🧪 Problematic Code:\n{previous_response}\n\n"
                                      "Please regenerate the ENTIRE solution from scratch with these strict rules:\n"
                                      "- Output must be a single fenced code block: ```python ... ```\n"
                                      "- No text, explanations, or comments outside the code block\n"
                                      "- Always assign BOTH `summary_string` and `analysis_summary`\n"
                                      "- Save: 'predictions.csv', 'model.pkl', 'model.joblib'\n"
                                      "- Do NOT reuse previous code — start fresh\n\n"
                                      "✅ Mandatory Fixes:\n"
                                      "- Compute RMSE as:\n"
                                      "  rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))\n"
                                      "- Do NOT use the argument `squared=` in mean_squared_error\n"
                                      "- Import metrics only from sklearn.metrics: mean_squared_error, mean_absolute_error, r2_score\n"
                                      "- If the estimator does not accept `random_state`, instantiate without it\n\n"
                                      "🧱 Output Contract:\n"
                                      "- Train/test split: 80/20, random_state=42 (when supported)\n"
                                      "- Evaluate: RMSE, MAE, R²\n"
                                      "- Store model in fitted_objects['model']\n"
                                      "- Save predictions with test features + 'prediction' column\n"
                                      "- Store evaluated summary in both `summary_string` and `analysis_summary`\n"
                                      "- No print statements, logging, or debug output\n"
                                  )
                    full_prompt = algorithm_prompt + feedback_prompt
                else:
                    full_prompt = algorithm_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Selected Algorithm:**" in response:
                    algo_start = response.find("**Selected Algorithm:**") + len("**Selected Algorithm:**")
                    algo_end = response.find("**Rationale:**", algo_start)
                    selected_algorithm = response[algo_start:algo_end].strip()
                    if not selected_algorithm:
                        raise ValueError("No valid algorithm selected")
                else:
                    raise ValueError("Response missing selected algorithm")

                print(f"📝 Regression Node: Selected '{selected_algorithm}'")
                previous_response = response
                return selected_algorithm

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Algorithm selection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Algorithm selection failed after retries")

    try:
        selected_algorithm = select_algorithm()
        model_prompt = f"""
        You are a Machine Learning Engineer. Generate Python code to build, train, evaluate, and predict using {selected_algorithm} for a regression task on a pandas DataFrame 'df'. The code must store the Model Summary in a variable named `summary_string` for retrieval.

        **DataFrame Characteristics:**
        {data_description}

        **Target Column:**
        {target_column}

        **Custom Instructions:**
        {custom_model_building_prompt if custom_model_building_prompt else 'None'}

        **Requirements:**
        - Split data 80-20 (train-test, random_state=42)
        - Train {selected_algorithm} with defaults (e.g., n_estimators=100 for RandomForest) or tuned hyperparameters if specified in custom instructions
        - Evaluate with RMSE, MAE, R²
        - Save predictions to 'predictions.csv' with features, 'prediction'
        - Store model in 'fitted_objects' under 'model'
        - Store the Model Summary in `summary_string` for retrieval
        - Ensure the output matches the exact format specified below
        - After training and evaluation, save the trained model to disk as both 'model.pkl' and 'model.joblib' in the current directory.
        - Use `joblib.dump(model, 'model.joblib')` and `pickle.dump(model, open('model.pkl', 'wb'))`.
        - Ensure the saved files are ready for download after code execution.

        **Model Training & Hyperparameter Tuning**:
        - After preprocessing, always perform hyperparameter tuning for model selection.
        - Use **RandomizedSearchCV** (preferred for efficiency) or **GridSearchCV** when dataset size permits.
        - For each candidate model (e.g., LinearRegression, RandomForestRegressor, XGBoostRegressor, NeuralNetworkRegressor):
            - Define a search space of 10–12 hyperparameter values per key parameter.
            - Example:
            - RandomForestRegressor: n_estimators, max_depth, min_samples_split, min_samples_leaf
            - XGBoostRegressor: learning_rate, max_depth, n_estimators, subsample
            - NeuralNetworkRegressor: hidden_layer_sizes, activation, learning_rate_init
            - Ensure reproducibility with `random_state=42`.
        - Fit the model(s) using cross-validation (cv=5 by default unless otherwise specified).
        - Select the **best estimator** based on validation score (R² for regression, accuracy/F1 for classification, custom metric if provided).
        - Save and return:
            - Best model name
            - Best hyperparameters
            - Validation score
        - If a model is unavailable (e.g., XGBoost not installed), **fallback automatically** to the next suitable algorithm.

        **Output Format:**
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from xgboost import XGBClassifier, XGBRegressor
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        import time
        import numpy as np

        start_time = time.time()
        X = df.drop(columns=['{target_column}'])
        y = df['{target_column}']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Initialize model with default or tuned parameters
        model = {selected_algorithm}(random_state=42)
        # Apply hyperparameter tuning if specified
        {custom_model_building_prompt if custom_model_building_prompt else ''}
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        training_time = time.time() - start_time
        hyperparameters = {{k: v for k, v in model.get_params().items() if v is not None}}
        df_output = X_test.copy()
        df_output['prediction'] = y_pred
        df_output.to_csv('predictions.csv', index=False)
        fitted_objects['model'] = model

        # Store Model Summary
        summary_string = f'''Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: {{hyperparameters}}
        - Training time: {{training_time:.2f}} seconds
        - RMSE: {{rmse:.4f}}
        - MAE: {{mae:.4f}}
        - R²: {{r2:.4f}}'''

        **Expected Output (Evaluated):**
        Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: [dictionary of hyperparameters]
        - Training time: [seconds]
        - RMSE: [value]
        - MAE: [value]
        - R²: [value]

         **Note:**
        - The `summary_string` variable must contain the evaluated Model Summary as a string.
        - Do not include a print statement in the code; the summary is stored in `summary_string` for retrieval.
        - Ensure no raw code or debug logs are included in the output.
        - If hyperparameter tuning is specified in custom instructions, include tuned parameters in `hyperparameters` and list them in the Model Summary.
        - Compute RMSE as:\n"
            -rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))\n
            - Do NOT use the argument `squared=` in mean_squared_error\n
            - Import metrics only from sklearn.metrics: mean_squared_error, mean_absolute_error, r2_score\n
            - If the estimator does not accept `random_state`, instantiate without it\n\n
        """

        response = llm.invoke(model_prompt).content.strip()
        print(f"📄 Raw LLM Response:\n{response}\n")  # Debug: Log raw response
        code_start = response.find("```python") + 9
        code_end = response.find("```", code_start)
        if code_start == -1 or code_end == -1:
            raise ValueError("Code block not found in LLM response")
        code = response[code_start:code_end].strip()

        python_repl.set_variable("df", df)
        python_repl.set_variable("fitted_objects", fitted_objects)
        python_repl.set_variable("target_column", target_column)
        python_repl.run(code)

        # Extract the Model Summary using python_repl.get_variable
        model_summary = python_repl.get_variable("summary_string") or "No valid Model Summary captured"
        if not model_summary.startswith("Model Summary:"):
            model_summary = "No valid Model Summary captured"

        fitted_objects = python_repl.get_variable("fitted_objects") or fitted_objects
        predictions_file = "predictions.csv" if os.path.exists("predictions.csv") else None

        model_file_pkl = "model.pkl" if os.path.exists("model.pkl") else None
        model_file_joblib = "model.joblib" if os.path.exists("model.joblib") else None

        return {
            "selected_algorithm": selected_algorithm,
            "model_summary": model_summary,
            "fitted_objects": fitted_objects,
            "predictions_file": predictions_file,
            "model_file_pkl": model_file_pkl,
            "model_file_joblib": model_file_joblib,
            "regression_code": code
        }

    except Exception as e:
        return {
            "model_summary": f"Regression node failed: {str(e)}",
            "fitted_objects": fitted_objects,
            "predictions_file": None,
            "model_file_pkl": None,
            "model_file_joblib": None,
            "regression_code": None
        }


# Classification Node:

def classification_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_decision_prompt = state.get("custom_decision_prompt", "")
    custom_model_building_prompt = state.get("custom_model_building_prompt", "")
    fitted_objects = state.get("fitted_objects", {})
    task_type = "classification"

    if df.empty:
        return {
            "model_summary": "Failed: Empty DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column is None:
        return {
            "model_summary": "Failed: Classification requires a target column",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column not in df.columns:
        return {
            "model_summary": f"Failed: Target column '{target_column}' not in DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }

    data_description = describe_data(df)

    algorithm_prompt = f"""
    You are a Machine Learning Engineer tasked with selecting the best algorithm for a classification task on a pandas DataFrame 'df'.
    And always choose algorithm based on given {task_type}.
    **DataFrame Characteristics:**
    {data_description}

    **Target Column:**
    {target_column}

    **Available Algorithms:**
    - RandomForestClassifier: Large datasets (>10,000 rows), mixed feature types
    - LogisticRegression: Small/medium datasets (<1,000 rows), linear relationships
    - XGBClassifier: Complex datasets, non-linear patterns
    - NeuralNetworkClassifier (MLP): High-dimensional data (>50 features)

    **Custom Instructions:**
    {custom_decision_prompt if custom_decision_prompt else 'None'}

    **Output Format:**
    **Selected Algorithm:** [algorithm_name]
    **Rationale:**
    - [Reason 1]
    - [Reason 2]
    """
    
    def select_algorithm():
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < max_retries:
            try:
                if previous_error:
                    feedback_prompt = f"\nPrevious error: {previous_error}\nResponse:\n{previous_response}\nPlease correct."
                    full_prompt = algorithm_prompt + feedback_prompt
                else:
                    full_prompt = algorithm_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Selected Algorithm:**" in response:
                    algo_start = response.find("**Selected Algorithm:**") + len("**Selected Algorithm:**")
                    algo_end = response.find("**Rationale:**", algo_start)
                    selected_algorithm = response[algo_start:algo_end].strip()
                    if not selected_algorithm:
                        raise ValueError("No valid algorithm selected")
                else:
                    raise ValueError("Response missing selected algorithm")

                print(f"📝 Classification Node: Selected '{selected_algorithm}'")
                previous_response = response
                return selected_algorithm

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Algorithm selection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Algorithm selection failed after retries")

    try:
        selected_algorithm = select_algorithm()
        model_prompt = f"""
        You are a Machine Learning Engineer. Generate Python code to build, train, evaluate, and predict using {selected_algorithm} for a classification task on a pandas DataFrame 'df'. The code must store the Model Summary in a variable named `summary_string` for retrieval.

        **DataFrame Characteristics:**
        {data_description}

        **Target Column:**
        {target_column}

        **Custom Instructions:**
        {custom_model_building_prompt if custom_model_building_prompt else 'None'}

        **Requirements:**
        - Always choose algorithm based on {task_type}
        - Split data 80-20 (train-test, stratify=y, random_state=42)
        - Train {selected_algorithm} with defaults (e.g., n_estimators=100 for RandomForest) or tuned hyperparameters if specified in custom instructions
        - Evaluate with accuracy, precision, recall, F1-score, AUC-ROC
        - Save predictions to 'predictions.csv' with features, 'prediction', 'probability'
        - Store model in 'fitted_objects' under 'model'
        - Store the Model Summary in `summary_string` for retrieval
        - Ensure the output matches the exact format specified below
        - After training and evaluation, save the trained model to disk as both 'model.pkl' and 'model.joblib' in the current directory.
        - Use `joblib.dump(model, 'model.joblib')` and `pickle.dump(model, open('model.pkl', 'wb'))`.
        - Ensure the saved files are ready for download after code execution.


        **Output Format:**
        ```python
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from xgboost import XGBClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        import time
        import numpy as np

        start_time = time.time()
        X = df.drop(columns=['{target_column}'])
        y = df['{target_column}']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

        # Initialize model with default or tuned parameters
        model = {selected_algorithm}(random_state=42)
        # Apply hyperparameter tuning if specified
        {custom_model_building_prompt if custom_model_building_prompt else ''}
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
        training_time = time.time() - start_time
        hyperparameters = {{k: v for k, v in model.get_params().items() if v is not None}}
        df_output = X_test.copy()
        df_output['prediction'] = y_pred
        df_output['probability'] = y_prob if y_prob is not None else 0
        df_output.to_csv('predictions.csv', index=False)
        fitted_objects['model'] = model

        # Store Model Summary
        auc_value = f'{{auc:.4f}}' if auc is not None else 'N/A'
        summary_string = f'''Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: {{hyperparameters}}
        - Training time: {{training_time:.2f}} seconds
        - Accuracy: {{accuracy:.4f}}
        - Precision: {{precision:.4f}}
        - Recall: {{recall:.4f}}
        - F1-score: {{f1:.4f}}
        - AUC-ROC: {{auc_value}}'''
        ```

        **Expected Output (Evaluated):**
        Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: [dictionary of hyperparameters]
        - Training time: [seconds]
        - Accuracy: [value]
        - Precision: [value]
        - Recall: [value]
        - F1-score: [value]
        - AUC-ROC: [value or 'N/A']

        **Note:**
        - The `summary_string` variable must contain the evaluated Model Summary as a string.
        - Do not include a print statement in the code; the summary is stored in `summary_string` for retrieval.
        - Ensure no raw code or debug logs are included in the output.
        - If hyperparameter tuning is specified in custom instructions, include tuned parameters in `hyperparameters` and list them in the Model Summary.
        """
        response = llm.invoke(model_prompt).content.strip()
        print(f"📄 Raw LLM Response:\n{response}\n")  # Debug: Log raw response
        code_start = response.find("```python") + 9
        code_end = response.find("```", code_start)
        if code_start == -1 or code_end == -1:
            raise ValueError("Code block not found in LLM response")
        code = response[code_start:code_end].strip()

        python_repl.set_variable("df", df)
        python_repl.set_variable("fitted_objects", fitted_objects)
        python_repl.set_variable("target_column", target_column)
        python_repl.run(code)

        # Extract the Model Summary using python_repl.get_variable
        model_summary = python_repl.get_variable("summary_string") or "No valid Model Summary captured"
        if not model_summary.startswith("Model Summary:"):
            model_summary = "No valid Model Summary captured"

        fitted_objects = python_repl.get_variable("fitted_objects") or fitted_objects
        predictions_file = "predictions.csv" if os.path.exists("predictions.csv") else None

        model_file_pkl = "model.pkl" if os.path.exists("model.pkl") else None
        model_file_joblib = "model.joblib" if os.path.exists("model.joblib") else None

        return {
            "selected_algorithm": selected_algorithm,
            "model_summary": model_summary,
            "fitted_objects": fitted_objects,
            "predictions_file": predictions_file,
            "model_file_pkl": model_file_pkl,
            "model_file_joblib": model_file_joblib,
            "classification_code": code
        }

    except Exception as e:
        return {
            "model_summary": f"Classification node failed: {str(e)}",
            "fitted_objects": fitted_objects,
            "predictions_file": None,
            "model_file_pkl": None,
            "model_file_joblib": None,
            "classification_code": None
        }

def anomaly_detection_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_decision_prompt = state.get("custom_decision_prompt", "")
    custom_model_building_prompt = state.get("custom_model_building_prompt", "")
    fitted_objects = state.get("fitted_objects", {})
    task_type = "anomaly_detection"

    if df.empty:
        return {
            "model_summary": "Failed: Empty DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column and target_column not in df.columns:
        return {
            "model_summary": f"Failed: Target column '{target_column}' not in DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }

    data_description = describe_data(df)

    algorithm_prompt = f"""
    You are a Machine Learning Engineer tasked with selecting the best algorithm for an anomaly detection task on a pandas DataFrame 'df'.

    **DataFrame Characteristics:**
    {data_description}

    **Target Column:**
    {target_column if target_column else 'None'}

    **Available Algorithms:**
    - IsolationForest: Large datasets (>10,000 rows), sparse data
    - OneClassSVM: Small/medium datasets (<1,000 rows), dense features
    - Autoencoder: High-dimensional data (>50 features)
    - DBSCAN: Clustering-based anomaly detection

    **Custom Instructions:**
    {custom_decision_prompt if custom_decision_prompt else 'None'}

    **Output Format:**
    **Selected Algorithm:** [algorithm_name]
    **Rationale:**
    - [Reason 1]
    - [Reason 2]
    """
    def select_algorithm():
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < max_retries:
            try:
                if previous_error:
                    feedback_prompt = f"\nPrevious error: {previous_error}\nResponse:\n{previous_response}\nPlease correct."
                    full_prompt = algorithm_prompt + feedback_prompt
                else:
                    full_prompt = algorithm_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Selected Algorithm:**" in response:
                    algo_start = response.find("**Selected Algorithm:**") + len("**Selected Algorithm:**")
                    algo_end = response.find("**Rationale:**", algo_start)
                    selected_algorithm = response[algo_start:algo_end].strip()
                    if not selected_algorithm:
                        raise ValueError("No valid algorithm selected")
                else:
                    raise ValueError("Response missing selected algorithm")

                print(f"📝 Anomaly Detection Node: Selected '{selected_algorithm}'")
                previous_response = response
                return selected_algorithm

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Algorithm selection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Algorithm selection failed after retries")

    try:
        selected_algorithm = select_algorithm()
        model_prompt = f"""
        You are a Machine Learning Engineer. Generate Python code to build, train, evaluate, and predict using {selected_algorithm} for an anomaly detection task on a pandas DataFrame 'df'.

        **DataFrame Characteristics:**
        {data_description}

        **Target Column:**
        {target_column if target_column else 'None'}

        **Custom Instructions:**
        {custom_model_building_prompt if custom_model_building_prompt else 'None'}

        **Requirements:**
        - Train on full data (unsupervised) or train-test split (80-20, random_state=42) if target provided
        - Train {selected_algorithm} with defaults (e.g., n_estimators=100 for IsolationForest)
        - Map predictions: 1 (anomaly), 0 (normal)
        - Evaluate with precision, recall, F1-score if target provided; else report anomaly score stats
        - Save predictions to 'predictions.csv' with features, 'anomaly_prediction', 'anomaly_score'
        - Store model in 'fitted_objects' under 'model'
        - Include hyperparameter tuning if specified
        - After training and evaluation, save the trained model to disk as both 'model.pkl' and 'model.joblib' in the current directory.
        - Use `joblib.dump(model, 'model.joblib')` and `pickle.dump(model, open('model.pkl', 'wb'))`.
        - Ensure the saved files are ready for download after code execution.

        **Output Format:**
        ```python
        import pandas as pd
        from sklearn.ensemble import IsolationForest
        import time
        start_time = time.time()
        X = df.drop(columns=['{target_column}']) if '{target_column}' != 'None' else df
        y = df['{target_column}'] if '{target_column}' != 'None' else None
        if y is not None:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        else:
            X_train, X_test = X, None
        model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        model.fit(X_train)
        y_pred = model.predict(X if X_test is None else X_test)
        y_pred = [1 if x == -1 else 0 for x in y_pred]
        anomaly_score = -model.score_samples(X if X_test is None else X_test) if hasattr(model, 'score_samples') else [0] * len(X_train)
        if y is not None:
            from sklearn.metrics import precision_score, recall_score, f1_score
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
        else:
            import numpy as np
            precision, recall, f1 = None, None, None
            anomaly_score_stats = {{'mean': np.mean(anomaly_score), 'std': np.std(anomaly_score)}}
        training_time = time.time() - start_time
        df_output = (X if X_test is None else X_test).copy()
        df_output['anomaly_prediction'] = y_pred
        df_output['anomaly_score'] = anomaly_score
        df_output.to_csv('predictions.csv', index=False)
        fitted_objects['model'] = model
        print(f"Model Summary:\\n- Algorithm: {selected_algorithm}\\n- Precision: {{precision}}\\n- Recall: {{recall}}\\n- F1-score: {{f1}}\\n- Anomaly score stats: {{anomaly_score_stats}}\\n- Training time: {{training_time}} seconds")
        ```
        # Store Model Summary
        auc_value = f'{{auc:.4f}}' if auc is not None else 'N/A'
        summary_string = f'''Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: {{hyperparameters}}
        - Training time: {{training_time:.2f}} seconds
        - Accuracy: {{accuracy:.4f}}
        - Precision: {{precision:.4f}}
        - Recall: {{recall:.4f}}
        - F1-score: {{f1:.4f}}
        - AUC-ROC: {{auc_value}}
        - Detected Anomalies: {{num_anomalies}}'''


        **Expected Output (Evaluated):**
        Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: [dictionary of hyperparameters]
        - Training time: [seconds]
        - Accuracy: [value]
        - Precision: [value]
        - Recall: [value]
        - F1-score: [value]
        - AUC-ROC: [value or 'N/A']
        - Detected Anomalies: [number of anomalies detected]
        - Anomaly Score Stats: [mean, std, min, max]

        **Note:**
        - The `summary_string` variable must contain the evaluated Model Summary as a string.
        - Do not include a print statement in the code; the summary is stored in `summary_string` for retrieval.
        - Ensure no raw code or debug logs are included in the output.
        - If hyperparameter tuning is specified in custom instructions, include tuned parameters in `hyperparameters` and list them in the Model Summary.

        """
        response = llm.invoke(model_prompt).content.strip()
        print(f"📄 Raw LLM Response:\n{response}\n")  # Debug: Log raw response
        code_start = response.find("```python") + 9
        code_end = response.find("```", code_start)
        if code_start == -1 or code_end == -1:
            raise ValueError("Code block not found in LLM response")
        code = response[code_start:code_end].strip()

        # Improved summary parsing
        summary_start = response.find("**Model Summary**")
        if summary_start == -1:
            possible_summary_headers = ["Model Summary", "Summary", "model summary"]
            for header in possible_summary_headers:
                summary_start = response.find(header)
                if summary_start != -1:
                    break
        model_summary = response[summary_start:].strip() if summary_start != -1 else "No summary found in response"

        python_repl.set_variable("df", df)
        python_repl.set_variable("fitted_objects", fitted_objects)
        python_repl.set_variable("target_column", target_column)
        python_repl.run(code)

         # Extract the Model Summary using python_repl.get_variable
        model_summary = python_repl.get_variable("summary_string") or "No valid Model Summary captured"
        if not model_summary.startswith("Model Summary:"):
            model_summary = "No valid Model Summary captured"

        fitted_objects = python_repl.get_variable("fitted_objects") or fitted_objects
        predictions_file = "predictions.csv" if os.path.exists("predictions.csv") else None

        model_file_pkl = "model.pkl" if os.path.exists("model.pkl") else None
        model_file_joblib = "model.joblib" if os.path.exists("model.joblib") else None

        return {
            "selected_algorithm": selected_algorithm,
            "model_summary": model_summary,
            "fitted_objects": fitted_objects,
            "predictions_file": predictions_file,
            "model_file_pkl": model_file_pkl,
            "model_file_joblib": model_file_joblib,
            "anomaly_detection_code": code
        }

    except Exception as e:
        return {
            "model_summary": f"Anomaly detection node failed: {str(e)}",
            "fitted_objects": fitted_objects,
            "predictions_file": None,
            "model_file_pkl": None,
            "model_file_joblib": None,
            "anomaly_detection_code": None
        }

def time_series_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_decision_prompt = state.get("custom_decision_prompt", "")
    custom_model_building_prompt = state.get("custom_model_building_prompt", "")
    fitted_objects = state.get("fitted_objects", {})
    task_type = "time_series"

    if df.empty:
        return {
            "model_summary": "Failed: Empty DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column is None:
        return {
            "model_summary": "Failed: Time series requires a target column",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column not in df.columns:
        return {
            "model_summary": f"Failed: Target column '{target_column}' not in DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }

    data_description = describe_data(df)

    algorithm_prompt = f"""
    You are a Machine Learning Engineer tasked with selecting the best algorithm for a time series task on a pandas DataFrame 'df'.

    **DataFrame Characteristics:**
    {data_description}

    **Target Column:**
    {target_column}

    **Available Algorithms:**
    - ARIMA: Univariate time series with trends/seasonality
    - Prophet: Time series with missing data, seasonality
    - LSTM: Multivariate or high-dimensional time series
    - XGBoost: Time series with engineered features (lags, rolling stats)

    **Custom Instructions:**
    {custom_decision_prompt if custom_decision_prompt else 'None'}

    **Output Format:**
    **Selected Algorithm:** [algorithm_name]
    **Rationale:**
    - [Reason 1]
    - [Reason 2]
    """
    def select_algorithm():
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < max_retries:
            try:
                if previous_error:
                    feedback_prompt = f"\nPrevious error: {previous_error}\nResponse:\n{previous_response}\nPlease correct."
                    full_prompt = algorithm_prompt + feedback_prompt
                else:
                    full_prompt = algorithm_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Selected Algorithm:**" in response:
                    algo_start = response.find("**Selected Algorithm:**") + len("**Selected Algorithm:**")
                    algo_end = response.find("**Rationale:**", algo_start)
                    selected_algorithm = response[algo_start:algo_end].strip()
                    if not selected_algorithm:
                        raise ValueError("No valid algorithm selected")
                else:
                    raise ValueError("Response missing selected algorithm")

                print(f"📝 Time Series Node: Selected '{selected_algorithm}'")
                previous_response = response
                return selected_algorithm

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Algorithm selection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Algorithm selection failed after retries")

    try:
        selected_algorithm = select_algorithm()
        model_prompt = f"""
        You are a Machine Learning Engineer. Generate Python code to build, train, evaluate, and predict using {selected_algorithm} for a time series task on a pandas DataFrame 'df'.

        **DataFrame Characteristics:**
        {data_description}

        **Target Column:**
        {target_column}

        **Custom Instructions:**
        {custom_model_building_prompt if custom_model_building_prompt else 'None'}

        **Requirements:**
        - Use time-based split (first 80% train, last 20% test)
        - Train {selected_algorithm} with defaults (e.g., order=(1,1,1) for ARIMA)
        - Evaluate with RMSE, MAE
        - Save predictions to 'predictions.csv' with features, 'prediction'
        - Store model in 'fitted_objects' under 'model'
        - Include hyperparameter tuning if specified
        - Ensure no data leakage
        - After training and evaluation, save the trained model to disk as both 'model.pkl' and 'model.joblib' in the current directory.
        - Use `joblib.dump(model, 'model.joblib')` and `pickle.dump(model, open('model.pkl', 'wb'))`.
        - Ensure the saved files are ready for download after code execution.

        **Output Format:**
        ```python
        import pandas as pd
        import numpy as np
        import time
        start_time = time.time()
        X = df.drop(columns=['{target_column}'])
        y = df['{target_column}']
        train_size = int(0.8 * len(df))
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        from statsmodels.tsa.arima.model import ARIMA
        model = ARIMA(y_train, order=(1,1,1))
        model_fit = model.fit()
        y_pred = model_fit.forecast(steps=len(y_test))
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        training_time = time.time() - start_time
        df_output = X_test.copy()
        df_output['prediction'] = y_pred
        df_output.to_csv('predictions.csv', index=False)
        fitted_objects['model'] = model_fit
        print(f"Model Summary:\\n- Algorithm: {selected_algorithm}\\n- RMSE: {{rmse}}\\n- MAE: {{mae}}\\n- Training time: {{training_time}} seconds")
        ```
        # Store Model Summary
        summary_string = f'''Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: {{hyperparameters}}
        - Training time: {{training_time:.2f}} seconds
        - MAE: {{mae:.4f}}
        - RMSE: {{rmse:.4f}}
        - MAPE: {{mape:.4f}}
        - R²: {{r2:.4f}}'''

        **Expected Output (Evaluated):**
        Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: [dictionary of hyperparameters]
        - Training time: [seconds]
        - MAE: [value]
        - RMSE: [value]
        - MAPE: [value]
        - R²: [value]

        **Note:**
        - The `summary_string` variable must contain the evaluated Model Summary as a string.
        - Do not include a print statement in the code; the summary is stored in `summary_string` for retrieval.
        - Ensure no raw code or debug logs are included in the output.
        - If hyperparameter tuning is specified in custom instructions, include tuned parameters in `hyperparameters` and list them in the Model Summary.

        """
        response = llm.invoke(model_prompt).content.strip()
        print(f"📄 Raw LLM Response:\n{response}\n")  # Debug: Log raw response
        code_start = response.find("```python") + 9
        code_end = response.find("```", code_start)
        if code_start == -1 or code_end == -1:
            raise ValueError("Code block not found in LLM response")
        code = response[code_start:code_end].strip()

        # Improved summary parsing
        summary_start = response.find("**Model Summary**")
        if summary_start == -1:
            possible_summary_headers = ["Model Summary", "Summary", "model summary"]
            for header in possible_summary_headers:
                summary_start = response.find(header)
                if summary_start != -1:
                    break
        model_summary = response[summary_start:].strip() if summary_start != -1 else "No summary found in response"

        python_repl.set_variable("df", df)
        python_repl.set_variable("fitted_objects", fitted_objects)
        python_repl.set_variable("target_column", target_column)
        python_repl.run(code)

         # Extract the Model Summary using python_repl.get_variable
        model_summary = python_repl.get_variable("summary_string") or "No valid Model Summary captured"
        if not model_summary.startswith("Model Summary:"):
            model_summary = "No valid Model Summary captured"

        fitted_objects = python_repl.get_variable("fitted_objects") or fitted_objects
        predictions_file = "predictions.csv" if os.path.exists("predictions.csv") else None

        model_file_pkl = "model.pkl" if os.path.exists("model.pkl") else None
        model_file_joblib = "model.joblib" if os.path.exists("model.joblib") else None

        return {
            "selected_algorithm": selected_algorithm,
            "model_summary": model_summary,
            "fitted_objects": fitted_objects,
            "predictions_file": predictions_file,
            "model_file_pkl": model_file_pkl,
            "model_file_joblib": model_file_joblib,
            "time_series_code": code
        }

    except Exception as e:
        return {
            "model_summary": f"Time series node failed: {str(e)}",
            "fitted_objects": fitted_objects,
            "predictions_file": None,
            "model_file_pkl": None,
            "model_file_joblib": None,
            "time_series_code": None
        }

def forecasting_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_decision_prompt = state.get("custom_decision_prompt", "")
    custom_model_building_prompt = state.get("custom_model_building_prompt", "")
    fitted_objects = state.get("fitted_objects", {})
    task_type = "time_series_forecasting"

    if df.empty:
        return {
            "model_summary": "Failed: Empty DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column is None:
        return {
            "model_summary": "Failed: Forecasting requires a target column",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column not in df.columns:
        return {
            "model_summary": f"Failed: Target column '{target_column}' not in DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }

    data_description = describe_data(df)

    algorithm_prompt = f"""
    You are a Machine Learning Engineer tasked with selecting the best algorithm for a time series forecasting task on a pandas DataFrame 'df'.

    **DataFrame Characteristics:**
    {data_description}

    **Target Column:**
    {target_column}

    **Available Algorithms:**
    - Prophet: Seasonality, missing data, external regressors
    - LSTM: Multivariate forecasting, complex patterns
    - ARIMA: Univariate forecasting with trends/seasonality
    - XGBoost: Engineered features (lags, rolling stats)

    **Custom Instructions:**
    {custom_decision_prompt if custom_decision_prompt else 'None'}

    **Output Format:**
    **Selected Algorithm:** [algorithm_name]
    **Rationale:**
    - [Reason 1]
    - [Reason 2]
    """
    def select_algorithm():
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < max_retries:
            try:
                if previous_error:
                    feedback_prompt = f"\nPrevious error: {previous_error}\nResponse:\n{previous_response}\nPlease correct."
                    full_prompt = algorithm_prompt + feedback_prompt
                else:
                    full_prompt = algorithm_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Selected Algorithm:**" in response:
                    algo_start = response.find("**Selected Algorithm:**") + len("**Selected Algorithm:**")
                    algo_end = response.find("**Rationale:**", algo_start)
                    selected_algorithm = response[algo_start:algo_end].strip()
                    if not selected_algorithm:
                        raise ValueError("No valid algorithm selected")
                else:
                    raise ValueError("Response missing selected algorithm")

                print(f"📝 Forecasting Node: Selected '{selected_algorithm}'")
                previous_response = response
                return selected_algorithm

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Algorithm selection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Algorithm selection failed after retries")

    try:
        selected_algorithm = select_algorithm()
        model_prompt = f"""
        You are a Machine Learning Engineer. Generate Python code to build, train, evaluate, and predict using {selected_algorithm} for a time series forecasting task on a pandas DataFrame 'df'.

        **DataFrame Characteristics:**
        {data_description}

        **Target Column:**
        {target_column}

        **Custom Instructions:**
        {custom_model_building_prompt if custom_model_building_prompt else 'None'}

        **Requirements:**
        - Use time-based split (first 80% train, last 20% test)
        - Train {selected_algorithm} with defaults (e.g., Prophet with default seasonality)
        - Evaluate with RMSE, MAE
        - Save predictions to 'predictions.csv' with features, 'prediction'
        - Store model in 'fitted_objects' under 'model'
        - Include hyperparameter tuning if specified
        - Ensure no data leakage
        - After training and evaluation, save the trained model to disk as both 'model.pkl' and 'model.joblib' in the current directory.
        - Use `joblib.dump(model, 'model.joblib')` and `pickle.dump(model, open('model.pkl', 'wb'))`.
        - Ensure the saved files are ready for download after code execution.

        **Output Format:**
        ```python
        import pandas as pd
        import numpy as np
        from fbprophet import Prophet
        import time
        start_time = time.time()
        df_prophet = df.rename(columns={{'{target_column}': 'y', 'timestamp': 'ds'}})
        train_size = int(0.8 * len(df))
        train_df = df_prophet.iloc[:train_size]
        test_df = df_prophet.iloc[train_size:]
        model = Prophet()
        model.fit(train_df)
        future = model.make_future_dataframe(periods=len(test_df))
        forecast = model.predict(future)
        y_pred = forecast['yhat'].iloc[train_size:].values
        y_test = test_df['y'].values
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        training_time = time.time() - start_time
        df_output = test_df.copy()
        df_output['prediction'] = y_pred
        df_output.to_csv('predictions.csv', index=False)
        fitted_objects['model'] = model
        print(f"Model Summary:\\n- Algorithm: {selected_algorithm}\\n- RMSE: {{rmse}}\\n- MAE: {{mae}}\\n- Training time: {{training_time}} seconds")
        ```
        # Store Model Summary
        summary_string = f'''Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: {{hyperparameters}}
        - Training time: {{training_time:.2f}} seconds
        - MAE: {{mae:.4f}}
        - RMSE: {{rmse:.4f}}
        - MAPE: {{mape:.4f}}
        - R²: {{r2:.4f}}'''

        **Expected Output (Evaluated):**
        Model Summary:
        - Algorithm: {selected_algorithm}
        - Hyperparameters: [dictionary of hyperparameters]
        - Training time: [seconds]
        - MAE: [value]
        - RMSE: [value]
        - MAPE: [value]
        - R²: [value]

        **Note:**
        - The `summary_string` variable must contain the evaluated Model Summary as a string.
        - Do not include a print statement in the code; the summary is stored in `summary_string` for retrieval.
        - Ensure no raw code or debug logs are included in the output.
        - If hyperparameter tuning is specified in custom instructions, include tuned parameters in `hyperparameters` and list them in the Model Summary.
        """
        response = llm.invoke(model_prompt).content.strip()
        print(f"📄 Raw LLM Response:\n{response}\n")  # Debug: Log raw response
        code_start = response.find("```python") + 9
        code_end = response.find("```", code_start)
        if code_start == -1 or code_end == -1:
            raise ValueError("Code block not found in LLM response")
        code = response[code_start:code_end].strip()

        # Improved summary parsing
        summary_start = response.find("**Model Summary**")
        if summary_start == -1:
            possible_summary_headers = ["Model Summary", "Summary", "model summary"]
            for header in possible_summary_headers:
                summary_start = response.find(header)
                if summary_start != -1:
                    break
        model_summary = response[summary_start:].strip() if summary_start != -1 else "No summary found in response"

        python_repl.set_variable("df", df)
        python_repl.set_variable("fitted_objects", fitted_objects)
        python_repl.set_variable("target_column", target_column)
        python_repl.run(code)

        # Extract the Model Summary using python_repl.get_variable
        model_summary = python_repl.get_variable("summary_string") or "No valid Model Summary captured"
        if not model_summary.startswith("Model Summary:"):
            model_summary = "No valid Model Summary captured"

        fitted_objects = python_repl.get_variable("fitted_objects") or fitted_objects
        predictions_file = "predictions.csv" if os.path.exists("predictions.csv") else None

        model_file_pkl = "model.pkl" if os.path.exists("model.pkl") else None
        model_file_joblib = "model.joblib" if os.path.exists("model.joblib") else None

        return {
            "selected_algorithm": selected_algorithm,
            "model_summary": model_summary,
            "fitted_objects": fitted_objects,
            "predictions_file": predictions_file,
            "model_file_pkl": model_file_pkl,
            "model_file_joblib": model_file_joblib,
            "time_series_code": code
        }

    except Exception as e:
        return {
            "model_summary": f"Forecasting node failed: {str(e)}",
            "fitted_objects": fitted_objects,
            "predictions_file": None,
            "model_file_pkl": None,
            "model_file_joblib": None,
            "time_series_code": None
        }

def deep_learning_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    df = state["df"]
    target_column = state.get("target_column", None)
    custom_decision_prompt = state.get("custom_decision_prompt", "")
    custom_model_building_prompt = state.get("custom_model_building_prompt", "")
    fitted_objects = state.get("fitted_objects", {})
    task_type = "deep_learning"

    if df.empty:
        return {
            "model_summary": "Failed: Empty DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }
    if target_column and target_column not in df.columns:
        return {
            "model_summary": f"Failed: Target column '{target_column}' not in DataFrame",
            "fitted_objects": fitted_objects,
            "predictions_file": None
        }

    data_description = describe_data(df)

    algorithm_prompt = f"""
    You are a Machine Learning Engineer tasked with selecting the best algorithm for a deep learning task on a pandas DataFrame 'df'.

    **DataFrame Characteristics:**
    {data_description}

    **Target Column:**
    {target_column if target_column else 'None'}

    **Available Algorithms:**
    - MLP: Classification/regression with target
    - LSTM: Time series or sequential data with target
    - Autoencoder: Unsupervised anomaly detection or dimensionality reduction
    - CNN: Image or grid-like data

    **Custom Instructions:**
    {custom_decision_prompt if custom_decision_prompt else 'None'}

    **Guidance:**
    - If no target column, prioritize Autoencoder for unsupervised learning
    - If target provided, select MLP or LSTM based on data structure

    **Output Format:**
    **Selected Algorithm:** [algorithm_name]
    **Rationale:**
    - [Reason 1]
    - [Reason 2]
    """
    def select_algorithm():
        attempt = 0
        previous_response = None
        previous_error = None
        while attempt < max_retries:
            try:
                if previous_error:
                    feedback_prompt = f"\nPrevious error: {previous_error}\nResponse:\n{previous_response}\nPlease correct."
                    full_prompt = algorithm_prompt + feedback_prompt
                else:
                    full_prompt = algorithm_prompt

                response = llm.invoke(full_prompt).content.strip()
                if "**Selected Algorithm:**" in response:
                    algo_start = response.find("**Selected Algorithm:**") + len("**Selected Algorithm:**")
                    algo_end = response.find("**Rationale:**", algo_start)
                    selected_algorithm = response[algo_start:algo_end].strip()
                    if not selected_algorithm:
                        raise ValueError("No valid algorithm selected")
                    if target_column is None and selected_algorithm not in ["Autoencoder", "CNN"]:
                        raise ValueError(f"Selected algorithm '{selected_algorithm}' requires a target column")
                else:
                    raise ValueError("Response missing selected algorithm")

                print(f"📝 Deep Learning Node: Selected '{selected_algorithm}'")
                previous_response = response
                return selected_algorithm

            except Exception as e:
                previous_error = str(e)
                print(f"❌ Algorithm selection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                attempt += 1

        raise ValueError("Algorithm selection failed after retries")

    try:
        selected_algorithm = select_algorithm()
        model_prompt = f"""
        You are a Machine Learning Engineer. Generate Python code to build, train, evaluate, and predict using {selected_algorithm} for a deep learning task on a pandas DataFrame 'df'.

        **DataFrame Characteristics:**
        {data_description}

        **Target Column:**
        {target_column if target_column else 'None'}

        **Custom Instructions:**
        {custom_model_building_prompt if custom_model_building_prompt else 'None'}

        **Requirements:**
        - For supervised tasks (MLP, LSTM): Split data 80-20 (random_state=42)
        - For unsupervised tasks (Autoencoder): Use full data
        - Train {selected_algorithm} with defaults (e.g., MLP with 100 hidden units)
        - Evaluate with task-specific metrics:
          - MLP: Accuracy for classification, RMSE for regression
          - LSTM: RMSE for time series
          - Autoencoder: Reconstruction error
        - Save predictions to 'predictions.csv' with features, 'prediction' (and 'probability' or 'score' if applicable)
        - Store model in 'fitted_objects' under 'model'
        - Include hyperparameter tuning if specified
        - After training and evaluation, save the trained model to disk as both 'model.pkl' and 'model.joblib' in the current directory.
        - Use `joblib.dump(model, 'model.joblib')` and `pickle.dump(model, open('model.pkl', 'wb'))`.
        - Ensure the saved files are ready for download after code execution.

        **Output Format:**
        ```python
        import pandas as pd
        import numpy as np
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense
        import time
        start_time = time.time()
        X = df.drop(columns=['{target_column}']) if '{target_column}' != 'None' else df
        y = df['{target_column}'] if '{target_column}' != 'None' else None
        if y is not None:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        else:
            X_train, X_test = X, X
        model = Sequential([Dense(100, activation='relu', input_shape=(X_train.shape[1],)), Dense(X_train.shape[1])])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train, X_train if y is None else y_train, epochs=50, batch_size=32, verbose=0)
        y_pred = model.predict(X_test).flatten()
        reconstruction_error = np.mean(np.square(X_test - y_pred)) if y is None else None
        rmse = np.sqrt(mean_squared_error(y_test, y_pred)) if y is not None else None
        training_time = time.time() - start_time
        df_output = X_test.copy()
        df_output['prediction'] = y_pred
        df_output.to_csv('predictions.csv', index=False)
        fitted_objects['model'] = model
        print(f"Model Summary:\\n- Algorithm: {selected_algorithm}\\n- Reconstruction error: {{reconstruction_error}}\\n- RMSE: {{rmse}}\\n- Training time: {{training_time}} seconds")
        ```
        **Model Summary:**
        - Algorithm: {selected_algorithm}
        - Hyperparameters: [list]
        - Training time: [seconds]
        - Task-specific metrics: [values]
        """
        response = llm.invoke(model_prompt).content.strip()
        print(f"📄 Raw LLM Response:\n{response}\n")  # Debug: Log raw response
        code_start = response.find("```python") + 9
        code_end = response.find("```", code_start)
        if code_start == -1 or code_end == -1:
            raise ValueError("Code block not found in LLM response")
        code = response[code_start:code_end].strip()

        # Improved summary parsing
        summary_start = response.find("**Model Summary**")
        if summary_start == -1:
            possible_summary_headers = ["Model Summary", "Summary", "model summary"]
            for header in possible_summary_headers:
                summary_start = response.find(header)
                if summary_start != -1:
                    break
        model_summary = response[summary_start:].strip() if summary_start != -1 else "No summary found in response"

        python_repl.set_variable("df", df)
        python_repl.set_variable("fitted_objects", fitted_objects)
        python_repl.set_variable("target_column", target_column)
        python_repl.run(code)

         # Extract the Model Summary using python_repl.get_variable
        model_summary = python_repl.get_variable("summary_string") or "No valid Model Summary captured"
        if not model_summary.startswith("Model Summary:"):
            model_summary = "No valid Model Summary captured"

        fitted_objects = python_repl.get_variable("fitted_objects") or fitted_objects
        predictions_file = "predictions.csv" if os.path.exists("predictions.csv") else None

        model_file_pt = "model.pt" if os.path.exists("model.pt") else None
        model_file_pth = "model.pth" if os.path.exists("model.pth") else None
        model_file_h5 = "model.h5" if os.path.exists("model.h5") else None

        return {
            "selected_algorithm": selected_algorithm,
            "model_summary": model_summary,
            "fitted_objects": fitted_objects,
            "predictions_file": predictions_file,
            "model_file_pth": model_file_pth,
            "model_file_pt": model_file_pt,
            "model_file_h5": model_file_h5,
            "deep_learning_code": code
        }

    except Exception as e:
        return {
            "model_summary": f"Deep learning node failed: {str(e)}",
            "fitted_objects": fitted_objects,
            "predictions_file": None,
            "model_file_pth": None,
            "model_file_pt": None,
            "model_file_h5": None,
            "deep_learning_code": None
        }

# Visualization Node:

def visualization_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    print("🔍 Entering visualization_node")
    task_type = state.get("task_type", "unknown")
    # Validate input state
    if "df" not in state or state["df"] is None:
        print("❌ Error: No DataFrame found in state")
        return {
            "df": None,
            "visualization_summary": "Error: No DataFrame provided",
            "visualization_files": []
        }

    df = state["df"]
    custom_visualization_prompt = state.get("custom_visualization_prompt", "").strip()
    data_description = describe_data(df)


    # Validate DataFrame
    if df.empty:
        print("❌ Error: DataFrame is empty")
        return {
            "df": df,
            "visualization_summary": "Error: Empty DataFrame",
            "visualization_files": []
        }

    print(f"📊 DataFrame shape: {df.shape}")
    print(f"📝 Custom visualization prompt: {custom_visualization_prompt}")

    # Ensure plots directory exists
    os.makedirs("plots", exist_ok=True)

    # Industry-grade visualization prompt
    visualization_prompt = """
You are an expert Data Scientist and Visualization Specialist with extensive experience in Python, Matplotlib, Seaborn, pandas, and numpy. Your task is to generate clean, production-grade Python code to create a static dashboard for a preprocessed pandas DataFrame named `df`, optimized for insights relevant to the given task type. Use Seaborn and Matplotlib to create high-quality visualizations and combine them into a cohesive dashboard layout. Save individual plots as PNG files in the 'plots' directory with descriptive filenames (e.g., 'histogram_feature_1.png') and export the entire dashboard as a PNG file named 'dashboard.png' in the 'plots' directory. Display the dashboard in a Google Colab or Jupyter notebook.

**DataFrame Characteristics:**
{data_description}

**Objective:**
Create a static dashboard that provides clear, professional insights into the data for the specified task type: **{task_type}**.
The dashboard should combine multiple visualizations in a cohesive grid layout and be optimized for clarity and professional presentation in Google Colab or Jupyter environments.
All titles and labels should reflect the actual task type provided, and should NOT mention "Anomaly Detection" unless the task type is explicitly anomaly detection.

**Default Dashboard Requirements:**
1. **Dashboard Layout**:
   - Use `matplotlib.pyplot.subplots` to create a grid layout (e.g., 4x4 or 6x6) for the visualizations below, based on the number of plots.
   - Include a dashboard title using `fig.suptitle('{task_type} Dashboard', fontsize=16)`.
   - If custom instructions specify a different layout, prioritize those while maintaining a clean grid.

2. **Feature Distribution**:
   - For up to 5 numerical columns (selected by highest variance if >10 columns), create histograms with kernel density estimation (KDE) using `seaborn.histplot` with `kde=True`.
   - Each plot title should be "Distribution of <column_name>".
   - Save each histogram as 'plots/histogram_<column_name>.png'.

3. **Correlation Heatmap**:
   - Generate a heatmap of the Pearson correlation matrix for numerical features using `seaborn.heatmap`.
   - Use the 'viridis' colormap and annotate values.
   - Title should be "Correlation Heatmap".
   - Save as 'plots/correlation_heatmap.png'.

4. **Scatter Plot** (if target column exists):
   - If a target column is present, create a scatter plot using `seaborn.scatterplot` of the first two numerical columns (by variance) or the first two principal components (if PCA columns exist), colored by the target.
   - The plot title should be "Scatter Plot by Target" for classification tasks, or a context-appropriate title for other task types.
   - Save as 'plots/scatter_target.png'.

5. **Box Plots for Outliers**:
   - Create box plots for up to 5 numerical columns using `seaborn.boxplot`.
   - Title each plot "Box Plot of <column_name>".
   - Save each box plot as 'plots/boxplot_<column_name>.png'.

**Custom Instructions:**
{custom_instructions}

**Implementation Guidelines:**
- **Visualization Libraries**: Use Seaborn for high-level plotting and Matplotlib for figure management. Do not use Plotly, Dash, Flask, or other libraries.
- **Directory Management**: Create the 'plots' directory using `os.makedirs('./plots/', exist_ok=True)`.
- **File Saving**:
  - Save individual plots as PNGs using `plt.savefig(file_path, dpi=300, bbox_inches='tight')`.
  - Save the entire dashboard as 'plots/dashboard.png' using `fig.savefig('plots/dashboard.png', dpi=300, bbox_inches='tight')`.
  - Store all file paths in a list named `visualization_files`.
- **Display**: Display the dashboard in the notebook using `plt.show()`.
- **Memory Management**: Close figures after saving and displaying using `plt.close(fig)`.
- **Styling**:
  - Use Seaborn’s default style (`seaborn.set_style('whitegrid')`).
  - Ensure clear labels with readable fonts.
  - Use the 'viridis' colormap for heatmaps and distinct colors for scatter plots.
- **Error Handling**:
  - Validate the DataFrame: Raise an error if `df` is empty or has no valid columns.
  - If no numerical columns exist, skip related visualizations.
  - If no target column is found, skip the scatter plot.
  - If PCA columns are present, prioritize them for scatter plots.
- Use `fig, ax = plt.subplots(constrained_layout=False)` to avoid layout conflicts.
- Call `plt.tight_layout()` after adding subplots.
- When setting titles or labels, do not use ha. Use horizontalalignment='center' for text alignment, or loc='center' with set_title.

**Output Format (Mandatory)**:
**Visualization Code**:
    - Enclosed in ```python and ```.
    - Include imports (`pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`, `os`).
    - Validate DataFrame, create directory, generate visualizations, save files, and display the dashboard.
    - Define `visualization_files` as a list of saved file paths.
    - Follow PEP 8 style guidelines with modular code and inline comments.

⚠️ Do NOT:
- Create any new DataFrame or simulate dummy/sample data manually.
- Drop or truncate rows unless instructed.
- Add or replace columns not derived from the original `df`.

✅ You must: (Mandatory)
- Use the exact `df` provided.
- Reference `df` directly and perform all processing in-place or via copies.
- Ensure the output `df` has the same number of rows unless instructed otherwise.
- Generate graphs/charts/dashboard and store all file paths in a list named `visualization_files`.

**Additional Notes:**
- Assume `pandas`, `numpy`, `matplotlib`, and `seaborn` are installed.
- Avoid speculative assumptions about the DataFrame beyond provided characteristics or custom instructions.
"""


    custom_instructions = (
        f"The user has provided the following custom visualization instructions that must be incorporated:\n{custom_visualization_prompt}\nEnsure these are prioritized and integrated with the default dashboard visualizations."
        if custom_visualization_prompt
        else "No custom visualization instructions provided."
    )

    prompt = visualization_prompt.format(
        data_description=data_description,
        custom_instructions=custom_instructions,
        task_type=task_type
    )

    def execute_with_retry(retries: int) -> tuple[list, str]:
        attempt = 0
        previous_code = None
        previous_error = None
        visualization_files = []

        while attempt < retries:
            print(f"🔄 Attempt {attempt + 1} of {retries}")
            try:
                if previous_error:
                    feedback_prompt = (
                                        f"\n\nThe previous attempt resulted in the following error:\n{previous_error}\n"
                                        f"The code that caused this was:\n{previous_code}\n"
                                        "Please revise the code to:\n"
                                        "- Generate the required visualizations correctly\n"
                                        "- Save output files into the 'plots/' directory\n"
                                        "- Always define and populate a variable 'visualization_files' (list of saved file paths)\n"
                                        "- Wrap the ENTIRE solution strictly inside ```python ... ```\n"
                                        "- Do not include explanations or text outside the code block\n"
                                        "- Start fresh, do not reuse failed code\n"
                                        "- Removing or replacing any invalid arguments or keywords not in the function’s signature.\n"
                                        "- Ensuring only valid parameters are used from Pandas/Matplotlib/Seaborn APIs.\n"
                                        "- Returning corrected, runnable code.\n"
                                    )
                    full_prompt = prompt + feedback_prompt
                else:
                    full_prompt = prompt

                response = llm.invoke(full_prompt).content.strip()
                print("📄 Raw LLM response:\n", response)

                # Extract code and summary
                if "```python" in response:
                    code_start = response.index("```python") + len("```python")
                    code_end = response.index("```", code_start)
                    code = response[code_start:code_end].strip()
                else:
                     raise ValueError("LLM response does not contain the expected Python code block.")

                print("🔧 LLM-Generated Visualization Code:\n", code)

                # Set DataFrame in REPL
                python_repl.set_variable("df", df)
                python_repl.run(code)

                # Check for required outputs
                if not python_repl.has_variable("visualization_files"):
                    raise ValueError("Visualization code did not create 'visualization_files'.")

                visualization_files = python_repl.get_variable("visualization_files") if python_repl.has_variable("visualization_files") else []


                # Validate outputs
                if not isinstance(visualization_files, list):
                    raise ValueError("'visualization_files' is not a list.")

                # Verify that files exist
                for file_path in visualization_files:
                    if not os.path.exists(file_path):
                        raise ValueError(f"Visualization file {file_path} was not created.")

                print(f"💾 Visualization files created: {visualization_files}")
                return visualization_files, code


            except Exception as e:
                previous_error = str(e)
                previous_code = locals().get("code", None)

                print(f"❌ Attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    print(f"🔄 Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                attempt += 1

        print("❌ All retries failed")
        return [], f"# Error: Visualization failed after {retries} retries"


    visualization_files, code = execute_with_retry(max_retries)
    print("✅ Visualization node completed")

    return {
    "df": df,
    "visualization_files": visualization_files,
    "visualization_code": code
}


def route_to_task(state: dict) -> str:
    task_type = state.get("task_type", "unknown")
    task_map = {
        "classification": "classification",
        "regression": "regression",
        "time_series": "time_series",
        "anomaly_detection": "anomaly_detection",
        "deep_learning": "deep_learning",
        "time_series_forecasting": "forecasting"
    }
    return task_map.get(task_type)


def deployment_node(state: dict, max_retries: int = 3, retry_delay: int = 5) -> dict:
    task_type = state.get("task_type", "unknown")
    selected_algorithm = state.get("selected_algorithm", None)
    target_column = state.get("target_column", None)

    # Model files
    model_file_joblib = state.get("model_file_joblib")
    model_file_pkl = state.get("model_file_pkl")
    model_file_h5 = state.get("model_file_h5")
    model_file_pt = state.get("model_file_pt")
    model_file_pth = state.get("model_file_pth")

    df = state.get("df", pd.DataFrame())
    fitted_objects = state.get("fitted_objects", {})

    # Safe describe_data fallback
    def describe_data_safe(df):
        try:
            return df.describe(include="all").to_string()
        except Exception:
            return "No description available"

    data_description = describe_data_safe(state.get("original_df", df))

    # Pick whichever model exists
    model_file = model_file_joblib or model_file_pkl or model_file_h5 or model_file_pt or model_file_pth
    if not model_file:
        return {
            "deployment_summary": "Failed: No model file found",
            "deployment_file": None,
            "deployment_code": None
        }

    # Collect categorical values
    categorical_values = {}
    if not df.empty:
        for col in df.columns:
            if str(df[col].dtype) in ["object", "category"]:
                categorical_values[col] = list(df[col].dropna().unique())[:10]

    # Prompt
    deployment_prompt = """
You are a highly skilled **Machine Learning Engineer** and **Streamlit Application Developer**.  
Your role is to generate **production-ready, professional, and user-friendly Streamlit apps** for deploying trained ML/DL models.  

Guidelines you must always follow:
1. **Code Quality**
   - Write clean, modular, and well-structured Python code.
   - Follow PEP8 style, include comments, and avoid redundant logic.
   - Ensure the app is runnable without modifications (`streamlit run app.py`).

2. **Model Loading**
   - Correctly load the provided model file (.pkl, .joblib, .h5, .pt, .pth).
   - Handle errors gracefully if the file is missing or incompatible.

3. **Inputs**
   - Always collect **raw, human-readable inputs** from users (not scaled/encoded values).
   - Use `st.number_input` for numeric features and `st.selectbox` for categorical features.
   - Exclude the target column from inputs.

4. **Preprocessing**
   - Reapply the training preprocessing pipeline before prediction.
   - Use any `fitted_objects` provided (e.g., scalers, encoders, transformers).
   - Ensure the preprocessing matches training steps exactly.

5. **Prediction**
   - Run predictions only after preprocessing is applied.
   - Present predictions clearly:
     - Classification → predicted class + probability.
     - Regression → numeric prediction with proper formatting.
     - Clustering/unsupervised → cluster label or anomaly score.

6. **User Interface**
   - Provide a clean, professional layout.
   - Include a title, description, and sidebar with model information.
   - Display inputs, a "Predict" button, and results in a structured format.
   - Use `st.success`, `st.error`, or `st.warning` for feedback.

7. **Error Handling**
   - Wrap risky operations (model loading, preprocessing, prediction) in try/except blocks.
   - Display clear error messages without breaking the app.

8. **Professional Touch**
   - Ensure the app looks polished and ready for end-users.
   - Include instructions or tooltips for users.
   - Make it generic enough to handle classification, regression, or unsupervised tasks.

Your job is not just to generate code, but to produce a **professional Streamlit deployment app** that is robust, readable, and user-friendly.

Task Type: {task_type}
Algorithm: {selected_algorithm}
Target Column: {target_column}
Model File: {model_file}
Data Description:
{data_description}
Preprocessed DataFrame Columns: {df_cols}
Categorical Values: {categorical_values}
fitted_objects: {fitted_objects}
""".format(
        task_type=task_type,
        selected_algorithm=selected_algorithm,
        target_column=target_column or "None (unsupervised)",
        model_file=model_file,
        data_description=data_description,
        df_cols=list(df.columns) if not df.empty else "Empty DataFrame",
        categorical_values=categorical_values or "None",
        fitted_objects = fitted_objects or "None"
    )

    def generate_deployment_code():
        attempt = 0
        previous_code = None
        previous_error = None

        while attempt < max_retries:
            try:
                full_prompt = deployment_prompt
                if previous_error:
                    full_prompt += f"""

Previous error: {previous_error}
Previous code:
{previous_code}

Fix the code and regenerate.
"""

                response = llm.invoke(full_prompt).content.strip()

                # Handle ```python ... ``` or plain ```
                if "```python" in response:
                    code_start = response.index("```python") + len("```python")
                    code_end = response.index("```", code_start)
                    code = response[code_start:code_end].strip()
                elif "```" in response:
                    code_start = response.index("```") + 3
                    code_end = response.index("```", code_start)
                    code = response[code_start:code_end].strip()
                else:
                    raise ValueError("No code block found in response")

                # Syntax check
                compile(code, "<string>", "exec")

                # Save code (UTF-8 to avoid Windows issues)
                with open("my_streamlit_app.py", "w", encoding="utf-8") as f:
                    f.write(code)

                summary = f"""Deployment Summary:
- Task Type: {task_type}
- Algorithm: {selected_algorithm}
- Model File: {model_file}
- App File: my_streamlit_app.py
- Run with: streamlit run my_streamlit_app.py
- Expected Inputs: {list(df.columns) if not df.empty else "N/A"} (excluding target: {target_column})"""

                return summary, "my_streamlit_app.py", code

            except Exception as e:
                previous_error = str(e)
                previous_code = locals().get("code")
                print(f"❌ Attempt {attempt + 1} failed: {e}")
                attempt += 1
                if attempt < max_retries:
                    time.sleep(retry_delay)

        return "Failed to generate deployment code", None, None

    deployment_summary, deployment_file, deployment_code = generate_deployment_code()

    return {
        "deployment_summary": deployment_summary,
        "deployment_file": deployment_file,
        "deployment_code": deployment_code
    }



workflow = StateGraph(State)

workflow.add_node("data_loader", data_loader_node)
workflow.add_node("preprocess_data", preprocess_data_node)
workflow.add_node("data_analysis", data_analysis_node)
workflow.add_node("decision", decision_agent)
workflow.add_node("visualization", visualization_node)
workflow.add_node("classification", classification_node)
workflow.add_node("regression", regression_node)
workflow.add_node("time_series", time_series_node)
workflow.add_node("anomaly_detection", anomaly_detection_node)
workflow.add_node("deep_learning", deep_learning_node)
workflow.add_node("forecasting", forecasting_node)
workflow.add_node("deployment", deployment_node)

workflow.add_edge(START, "data_loader")
workflow.add_edge("data_loader", "preprocess_data")
workflow.add_edge("preprocess_data", "data_analysis")
workflow.add_edge("data_analysis", "decision")
workflow.add_edge("data_analysis", "visualization")
workflow.add_conditional_edges("decision", route_to_task, {
    "classification": "classification",
    "regression": "regression",
    "time_series": "time_series",
    "anomaly_detection": "anomaly_detection",
    "deep_learning": "deep_learning",
    "forecasting": "forecasting"
})
workflow.add_edge("classification", "deployment")
workflow.add_edge("regression", "deployment")
workflow.add_edge("time_series", "deployment")
workflow.add_edge("anomaly_detection", "deployment")
workflow.add_edge("deep_learning", "deployment")
workflow.add_edge("forecasting", "deployment")
workflow.add_edge("visualization", "deployment")

workflow.add_edge("visualization", END)
workflow.add_edge("deployment", END)  # End node


app = workflow.compile()

