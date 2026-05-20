import io
import time
import zipfile
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


def _is_streamlit_runtime() -> bool:
    try:
        from streamlit import runtime
    except Exception:
        return False

    return bool(runtime.exists())


if not _is_streamlit_runtime():
    print("Run this app with: streamlit run streamlit_app.py")
    raise SystemExit(0)


st.set_page_config(
    page_title="EEG Emotion Classifier + Predictor",
    page_icon="🧠",
    layout="wide"
)


# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────

def set_random_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass


def fig_to_png_bytes(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")  # SPEED: dpi 300→150
    buffer.seek(0)
    return buffer.getvalue()


def plot_confusion_matrix(cm, class_names, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_accuracy_comparison(results_dict):
    names = list(results_dict.keys())
    values = list(results_dict.values())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, values)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=35)
    for i, value in enumerate(values):
        ax.text(i, value + 0.01, f"{value * 100:.2f}%", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def normalize_emotion_label(value) -> str:
    text = str(value).strip()
    lowered = text.lower()
    label_map = {
        "neg": "NEGATIVE", "negative": "NEGATIVE",
        "neu": "NEUTRAL",  "neutral": "NEUTRAL",
        "pos": "POSITIVE", "positive": "POSITIVE",
    }
    return label_map.get(lowered, text.upper())


def normalize_three_class_target(series: pd.Series) -> pd.Series:
    normalized = series.map(normalize_emotion_label).astype(str)
    unique_values = list(pd.unique(normalized))
    if len(unique_values) != 3:
        return normalized
    numeric_order = []
    for value in unique_values:
        try:
            numeric_order.append((float(value), value))
        except Exception:
            return normalized
    sentiment_labels = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
    mapping = {
        value: sentiment_labels[index]
        for index, (_, value) in enumerate(sorted(numeric_order, key=lambda item: item[0]))
    }
    return normalized.map(lambda item: mapping.get(item, item))


def prediction_message(predicted_label: str) -> str:
    label = normalize_emotion_label(predicted_label)
    message_map = {
        "POSITIVE": "😊 You look happy, stay happy like that always.",
        "NEGATIVE": "😟 You seem stressed and anxious, please take some rest.",
        "NEUTRAL":  "😌 No worries, you seem calm.",
    }
    return message_map.get(label, f"Predicted emotion: {label}")


# SPEED: wrap heavy preprocessing in cache so it doesn't re-run on every widget interaction
@st.cache_data(show_spinner=False)
def preprocess_data(csv_bytes: bytes, target_column: str, test_size: float, random_state: int):
    """Cache-friendly version: accepts raw CSV bytes so Streamlit can hash the input."""
    df = pd.read_csv(io.BytesIO(csv_bytes))

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")

    df = df.dropna(subset=[target_column])
    y_raw = normalize_three_class_target(df[target_column])
    feature_df = df.drop(columns=[target_column])
    numeric_feature_df = feature_df.select_dtypes(include=[np.number]).copy()

    if numeric_feature_df.empty:
        raise ValueError("No numeric feature columns found.")

    feature_medians = numeric_feature_df.median(numeric_only=True)
    numeric_feature_df = numeric_feature_df.fillna(feature_medians)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    if len(label_encoder.classes_) < 2:
        raise ValueError("Target column must contain at least 2 classes.")

    X = numeric_feature_df.values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    prediction_scaler = StandardScaler()
    X_full_s = prediction_scaler.fit_transform(X)

    return {
        "X_train": X_train, "X_test": X_test,
        "X_train_s": X_train_s, "X_test_s": X_test_s,
        "X_full": X, "X_full_s": X_full_s,
        "y_train": y_train, "y_test": y_test, "y_full": y,
        "feature_names": numeric_feature_df.columns.tolist(),
        "feature_medians": feature_medians,
        "label_encoder": label_encoder,
        "scaler": scaler,
        "prediction_scaler": prediction_scaler,
        "target_column": target_column,
        "clean_df": pd.concat([numeric_feature_df, y_raw.rename(target_column)], axis=1),
    }


def evaluate_sklearn_model(name, model, X_train, X_test, y_train, y_test, class_names, input_mode):
    start = time.time()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    runtime = time.time() - start

    acc = accuracy_score(y_test, preds)
    report_dict = classification_report(y_test, preds, target_names=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, preds, target_names=class_names, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    return {
        "name": name, "model": model, "input_mode": input_mode,
        "accuracy": acc, "runtime": runtime,
        "report_dict": report_dict, "report_text": report_text, "confusion_matrix": cm,
    }


def pack_dl_result(name, model, input_mode, y_test, preds, class_names, runtime):
    acc = accuracy_score(y_test, preds)
    report_dict = classification_report(y_test, preds, target_names=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, preds, target_names=class_names, zero_division=0)
    cm = confusion_matrix(y_test, preds)
    return {
        "name": name, "model": model, "input_mode": input_mode,
        "accuracy": acc, "runtime": runtime,
        "report_dict": report_dict, "report_text": report_text, "confusion_matrix": cm,
    }


# ─────────────────────────────────────────────
# SPEED: prediction no longer retrains the model.
# The model used for evaluation is saved and reused directly.
# ─────────────────────────────────────────────

def train_deep_learning_models(data, class_names, epochs, batch_size, validation_split, use_early_stopping):
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except Exception as exc:
        st.error("TensorFlow is not installed. Install tensorflow-cpu to enable deep learning.")
        st.exception(exc)
        return []

    results = []
    X_train_s = data["X_train_s"]
    X_test_s  = data["X_test_s"]
    y_train   = data["y_train"]
    y_test    = data["y_test"]
    num_classes = len(class_names)

    # SPEED: patience 5→3 means EarlyStopping fires faster
    callbacks = []
    if use_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        )

    # MLP
    start = time.time()
    mlp = models.Sequential([
        layers.Input(shape=(X_train_s.shape[1],)),
        layers.Dense(128, activation="relu"),   # SPEED: 256→128
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),    # SPEED: removed one hidden layer
        layers.Dense(num_classes, activation="softmax"),
    ])
    mlp.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    mlp.fit(X_train_s, y_train, epochs=epochs, batch_size=batch_size,
            validation_split=validation_split, callbacks=callbacks, verbose=0)
    mlp_preds = np.argmax(mlp.predict(X_test_s, verbose=0), axis=1)
    results.append(pack_dl_result("MLP", mlp, "scaled_flat", y_test, mlp_preds, class_names, time.time() - start))

    # CNN 1D
    X_train_cnn = X_train_s.reshape(-1, X_train_s.shape[1], 1)
    X_test_cnn  = X_test_s.reshape(-1, X_test_s.shape[1], 1)

    start = time.time()
    cnn = models.Sequential([
        layers.Input(shape=(X_train_cnn.shape[1], 1)),
        layers.Conv1D(32, 7, activation="relu", padding="same"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 5, activation="relu", padding="same"),
        layers.GlobalAveragePooling1D(),         # SPEED: removed second MaxPool + extra Dense
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cnn.fit(X_train_cnn, y_train, epochs=epochs, batch_size=batch_size,
            validation_split=validation_split, callbacks=callbacks, verbose=0)
    cnn_preds = np.argmax(cnn.predict(X_test_cnn, verbose=0), axis=1)
    results.append(pack_dl_result("CNN", cnn, "scaled_cnn", y_test, cnn_preds, class_names, time.time() - start))

    # CNN-LSTM-Attention
    start = time.time()
    inp = tf.keras.Input(shape=(X_train_cnn.shape[1], 1))
    x   = layers.Conv1D(32, 5, activation="relu", padding="same")(inp)
    x   = layers.MaxPooling1D(2)(x)
    x   = layers.LSTM(32, return_sequences=True)(x)  # SPEED: kept small (32 units)
    att = layers.Attention()([x, x])
    x   = layers.GlobalAveragePooling1D()(att)
    x   = layers.Dense(64, activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    lstm_model = models.Model(inp, out)
    lstm_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    lstm_model.fit(X_train_cnn, y_train, epochs=epochs, batch_size=batch_size,
                   validation_split=validation_split, callbacks=callbacks, verbose=0)
    lstm_preds = np.argmax(lstm_model.predict(X_test_cnn, verbose=0), axis=1)
    results.append(pack_dl_result("CNN-LSTM-Attention", lstm_model, "scaled_cnn", y_test, lstm_preds, class_names, time.time() - start))

    return results


def result_table(all_results):
    return pd.DataFrame([
        {
            "Algorithm": r["name"],
            "Model Type": "Deep Learning" if r["name"] in ["MLP", "CNN", "CNN-LSTM-Attention"] else "Machine Learning",
            "Accuracy": r["accuracy"],
            "Accuracy (%)": f"{r['accuracy'] * 100:.2f}%",
            "Runtime (sec)": round(r["runtime"], 2),
            "Dataset": "Uploaded EEG CSV",
            "Remarks": {
                "RandomForest": "Ensemble-based classifier",
                "XGBoost": "Boosted decision trees",
                "SVM": "Kernel-based classifier",
                "LogisticRegression": "Linear baseline model",
                "KNN": "Distance-based classifier",
                "MLP": "Fully connected neural network",
                "CNN": "1D convolution over EEG feature vector",
                "CNN-LSTM-Attention": "Conv1D + LSTM + Attention",
            }.get(r["name"], ""),
        }
        for r in all_results
    ]).sort_values("Accuracy", ascending=False).reset_index(drop=True)


def build_download_zip(results_df, report_texts, cm_images, accuracy_image, predictions_df=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("results_table.csv", results_df.to_csv(index=False))
        zf.writestr("accuracy_comparison.png", accuracy_image)
        for model_name, report_text in report_texts.items():
            safe_name = model_name.replace(" ", "_").replace("/", "_")
            zf.writestr(f"classification_report_{safe_name}.txt", report_text)
        for model_name, image_bytes in cm_images.items():
            safe_name = model_name.replace(" ", "_").replace("/", "_")
            zf.writestr(f"confusion_matrix_{safe_name}.png", image_bytes)
        if predictions_df is not None:
            zf.writestr("predictions.csv", predictions_df.to_csv(index=False))
    buffer.seek(0)
    return buffer.getvalue()


def prepare_prediction_features(row_df: pd.DataFrame, artifacts: Dict) -> Tuple[np.ndarray, List[str]]:
    messages = []
    feature_names  = artifacts["feature_names"]
    target_column  = artifacts["target_column"]
    medians        = artifacts["feature_medians"]

    pred_df = row_df.copy()

    if target_column in pred_df.columns:
        pred_df = pred_df.drop(columns=[target_column])
        messages.append(f"Dropped target column '{target_column}' from prediction input.")

    extra_cols = [c for c in pred_df.columns if c not in feature_names]
    if extra_cols:
        pred_df = pred_df.drop(columns=extra_cols)
        messages.append(f"Ignored {len(extra_cols)} extra column(s) not used during training.")

    missing_cols = [c for c in feature_names if c not in pred_df.columns]
    if missing_cols:
        for col in missing_cols:
            pred_df[col] = medians[col] if col in medians.index else 0
        messages.append(f"Filled {len(missing_cols)} missing feature column(s) using training medians.")

    pred_df = pred_df[feature_names]
    pred_df = pred_df.apply(pd.to_numeric, errors="coerce")
    pred_df = pred_df.fillna(medians)

    return pred_df.values, messages


def predict_with_model(model_result: Dict, X_raw: np.ndarray, artifacts: Dict):
    """
    SPEED: Uses the already-trained model stored in session state.
    No retraining on the full dataset before prediction.
    """
    model         = model_result["model"]
    input_mode    = model_result["input_mode"]
    scaler        = artifacts.get("prediction_scaler", artifacts["scaler"])
    label_encoder = artifacts["label_encoder"]
    class_names   = [str(x) for x in label_encoder.classes_]
    X_scaled      = scaler.transform(X_raw)

    if input_mode == "raw":
        pred_encoded = model.predict(X_raw)
        probs = model.predict_proba(X_raw) if hasattr(model, "predict_proba") else None
    elif input_mode == "scaled":
        pred_encoded = model.predict(X_scaled)
        probs = model.predict_proba(X_scaled) if hasattr(model, "predict_proba") else None
    elif input_mode == "scaled_flat":
        probs = model.predict(X_scaled, verbose=0)
        pred_encoded = np.argmax(probs, axis=1)
    elif input_mode == "scaled_cnn":
        X_cnn = X_scaled.reshape(-1, X_scaled.shape[1], 1)
        probs = model.predict(X_cnn, verbose=0)
        pred_encoded = np.argmax(probs, axis=1)
    else:
        raise ValueError(f"Unknown input mode: {input_mode}")

    pred_labels = label_encoder.inverse_transform(np.asarray(pred_encoded, dtype=int))
    pred_df = pd.DataFrame({"Row": np.arange(1, len(pred_labels) + 1), "Predicted Emotion": pred_labels})

    if probs is not None:
        prob_df = pd.DataFrame(probs, columns=[f"Probability_{c}" for c in class_names])
        pred_df = pd.concat([pred_df, prob_df], axis=1)

    return pred_df


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────

st.title("🧠 EEG Emotion Classification + User Prediction Website")
st.caption(
    "Upload the EEG training CSV, train models, view accuracies, and then upload a single-row CSV to predict "
    "whether the emotion is POSITIVE, NEUTRAL, or NEGATIVE."
)

with st.sidebar:
    st.header("Settings")
    uploaded_file = st.file_uploader("Upload training CSV file", type=["csv"], key="training_csv")

    st.divider()
    st.subheader("Training options")
    test_size    = st.slider("Test size",     min_value=0.10, max_value=0.40, value=0.20, step=0.05)
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)

    st.divider()
    st.subheader("Model options")
    run_ml = st.checkbox("Run machine learning models", value=True)
    run_dl = st.checkbox("Run deep learning models",    value=False)

    # SPEED: default epochs lowered from 20 → 10
    epochs           = st.slider("Deep learning epochs", 5, 50, 10, 5)
    batch_size       = st.selectbox("Batch size", [16, 32, 64, 128], index=1)
    validation_split = st.slider("Validation split", 0.10, 0.30, 0.20, 0.05)
    use_early_stopping = st.checkbox("Use early stopping", value=True)

    if run_dl:
        st.info("💡 Tip: enable early stopping and keep epochs ≤ 10 for a fast demo.")

if "trained_artifacts" not in st.session_state:
    st.session_state.trained_artifacts = None
if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None

if uploaded_file is None:
    st.info("Upload your full `emotions.csv` training file to begin.")
    st.markdown(
        """
        ### Expected training CSV format
        - One target column, usually named `label`
        - Numeric EEG feature columns
        - Example target classes: `NEGATIVE`, `NEUTRAL`, `POSITIVE`

        ### Prediction workflow
        1. Upload full training CSV.
        2. Click **Run Training + Analysis**.
        3. Upload a one-row CSV with the same feature columns.
        4. The app predicts **POSITIVE / NEUTRAL / NEGATIVE**.
        """
    )
    st.stop()

try:
    csv_bytes = uploaded_file.getvalue()  # raw bytes for caching
    df = pd.read_csv(io.BytesIO(csv_bytes))
except Exception as exc:
    st.error("Could not read the uploaded training CSV file.")
    st.exception(exc)
    st.stop()

st.subheader("1. Training Dataset Preview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows",           df.shape[0])
c2.metric("Columns",        df.shape[1])
c3.metric("Missing values", int(df.isna().sum().sum()))
st.dataframe(df.head(), use_container_width=True)

possible_target = "label" if "label" in df.columns else df.columns[-1]
target_column = st.selectbox(
    "Select target column",
    options=list(df.columns),
    index=list(df.columns).index(possible_target),
)

if st.button("🚀 Run Training + Analysis", type="primary"):
    set_random_seed(int(random_state))
    st.session_state.prediction_results = None

    try:
        # SPEED: cached — won't re-run if csv_bytes + params haven't changed
        data = preprocess_data(
            csv_bytes=csv_bytes,
            target_column=target_column,
            test_size=float(test_size),
            random_state=int(random_state),
        )
    except Exception as exc:
        st.error("Preprocessing failed.")
        st.exception(exc)
        st.stop()

    label_encoder = data["label_encoder"]
    class_names   = [str(x) for x in label_encoder.classes_]
    all_results   = []
    progress      = st.progress(0)
    status        = st.empty()

    if run_ml:
        ml_models = [
            # SPEED: n_estimators 300→100 (3× faster, nearly same accuracy)
            ("RandomForest",      RandomForestClassifier(n_estimators=100, random_state=int(random_state), n_jobs=-1), "raw"),
            # SPEED: probability=False removes Platt scaling overhead
            ("SVM",               SVC(probability=False), "scaled"),
            # SPEED: max_iter 2000→500 is sufficient for standardised data
            ("LogisticRegression", LogisticRegression(max_iter=500, random_state=int(random_state), n_jobs=-1), "scaled"),
            ("KNN",               KNeighborsClassifier(7, n_jobs=-1), "scaled"),
        ]

        if XGBOOST_AVAILABLE:
            ml_models.insert(
                1,
                ("XGBoost", XGBClassifier(
                    eval_metric="mlogloss",
                    random_state=int(random_state),
                    n_estimators=100,   # SPEED: default is 100, kept explicit
                    tree_method="hist", # SPEED: faster tree method
                    device="cpu",
                ), "raw"),
            )
        else:
            st.warning("XGBoost not available. Install `xgboost` to enable it.")

        for idx, (name, model, input_mode) in enumerate(ml_models, start=1):
            status.write(f"Training {name}…")
            X_tr = data["X_train_s"] if input_mode == "scaled" else data["X_train"]
            X_te = data["X_test_s"]  if input_mode == "scaled" else data["X_test"]
            result = evaluate_sklearn_model(
                name, model, X_tr, X_te,
                data["y_train"], data["y_test"],
                class_names, input_mode=input_mode,
            )
            all_results.append(result)
            progress.progress(min(idx / max(len(ml_models), 1), 1.0))

    if run_dl:
        status.write("Training deep learning models…")
        dl_results = train_deep_learning_models(
            data=data, class_names=class_names,
            epochs=int(epochs), batch_size=int(batch_size),
            validation_split=float(validation_split),
            use_early_stopping=use_early_stopping,
        )
        all_results.extend(dl_results)

    progress.progress(1.0)
    status.write("✅ Done.")

    if not all_results:
        st.warning("No models were selected.")
        st.stop()

    results_df        = result_table(all_results)
    best_model_name   = str(results_df.iloc[0]["Algorithm"])
    best_model_result = next(r for r in all_results if r["name"] == best_model_name)

    st.session_state.trained_artifacts = {
        "data": data,
        "feature_names":    data["feature_names"],
        "feature_medians":  data["feature_medians"],
        "label_encoder":    data["label_encoder"],
        "scaler":           data["scaler"],
        "prediction_scaler": data["prediction_scaler"],
        "target_column":    data["target_column"],
        "class_names":      class_names,
        "all_results":      all_results,
        "results_df":       results_df,
        "best_model_name":  best_model_name,
        "best_model_result": best_model_result,
    }


# ─────────────────────────────────────────────
# Results display
# ─────────────────────────────────────────────

artifacts = st.session_state.trained_artifacts

if artifacts is not None:
    data        = artifacts["data"]
    class_names = artifacts["class_names"]
    all_results = artifacts["all_results"]
    results_df  = artifacts["results_df"]
    best_row    = results_df.iloc[0]

    st.subheader("2. Preprocessing Summary")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Numeric features used", len(data["feature_names"]))
    p2.metric("Classes",               len(class_names))
    p3.metric("Training samples",      len(data["y_train"]))
    p4.metric("Testing samples",       len(data["y_test"]))

    class_dist = data["clean_df"][target_column].value_counts().rename_axis("Class").reset_index(name="Count")
    st.write("Class distribution:")
    st.dataframe(class_dist, use_container_width=True)

    st.subheader("3. Results")
    b1, b2, b3 = st.columns(3)
    b1.metric("Best Model",    str(best_row["Algorithm"]))
    b2.metric("Best Accuracy", str(best_row["Accuracy (%)"]))
    b3.metric("Models Trained", len(results_df))
    st.dataframe(results_df.drop(columns=["Accuracy"]), use_container_width=True)

    st.subheader("4. Accuracy Comparison")
    results_dict = {r["name"]: r["accuracy"] for r in all_results}
    acc_fig  = plot_accuracy_comparison(results_dict)
    st.pyplot(acc_fig)
    acc_image = fig_to_png_bytes(acc_fig)
    st.download_button("Download accuracy graph", data=acc_image,
                       file_name="accuracy_comparison.png", mime="image/png")

    st.subheader("5. Classification Reports")
    report_texts = {}
    report_tabs  = st.tabs([r["name"] for r in all_results])
    for tab, result in zip(report_tabs, all_results):
        with tab:
            report_texts[result["name"]] = result["report_text"]
            report_df = pd.DataFrame(result["report_dict"]).transpose()
            st.dataframe(report_df, use_container_width=True)
            st.code(result["report_text"])

    st.subheader("6. Confusion Matrices")
    cm_images = {}
    cm_tabs   = st.tabs([r["name"] for r in all_results])
    for tab, result in zip(cm_tabs, all_results):
        with tab:
            cm_fig = plot_confusion_matrix(
                result["confusion_matrix"], class_names, f"{result['name']} Confusion Matrix"
            )
            st.pyplot(cm_fig)
            cm_images[result["name"]] = fig_to_png_bytes(cm_fig)

    # ─────────────────────────────────────────────
    # Prediction section
    # ─────────────────────────────────────────────
    st.subheader("7. Predict Emotion for New Row")
    st.success(
        "Training complete. Upload a one-row CSV with the same feature columns to predict "
        "POSITIVE, NEUTRAL, or NEGATIVE."
    )

    with st.expander("What should the prediction CSV contain?", expanded=False):
        st.markdown(
            f"""
            - One row or multiple rows with the same EEG feature columns used during training.
            - The `{artifacts['target_column']}` column is optional; if present it is ignored.
            - Extra columns are ignored; missing columns are filled with training medians.
            """
        )

    model_names         = [r["name"] for r in all_results]
    default_model_index = model_names.index(artifacts["best_model_name"])
    selected_model_name = st.selectbox(
        "Select trained model for prediction",
        options=model_names, index=default_model_index,
    )
    # SPEED: use already-trained model from session state — no retraining
    selected_model = next(r for r in all_results if r["name"] == selected_model_name)

    prediction_file = st.file_uploader(
        "Upload one-row CSV for prediction", type=["csv"], key="prediction_csv"
    )

    if prediction_file is not None:
        try:
            pred_input_df = pd.read_csv(prediction_file)
        except Exception as exc:
            st.error("Could not read the prediction CSV file.")
            st.exception(exc)
            st.stop()

        st.write("Prediction input preview:")
        st.dataframe(pred_input_df.head(), use_container_width=True)

        if st.button("🔮 Predict Emotion", type="primary"):
            try:
                X_new, messages = prepare_prediction_features(pred_input_df, artifacts)

                # SPEED: directly use the already-trained selected_model — no fit_model_for_prediction call
                prediction_results = predict_with_model(selected_model, X_new, artifacts)
                st.session_state.prediction_results = prediction_results

                for msg in messages:
                    st.info(msg)

                top_prediction = normalize_emotion_label(prediction_results.iloc[0]["Predicted Emotion"])
                st.metric("Predicted Emotion for Row 1", top_prediction)

                if len(prediction_results) == 1:
                    message = prediction_message(top_prediction)
                    if top_prediction == "NEGATIVE":
                        st.error(message)
                    elif top_prediction == "NEUTRAL":
                        st.info(message)
                    else:
                        st.success(message)
                else:
                    st.dataframe(prediction_results, use_container_width=True)

                st.download_button(
                    "Download predictions CSV",
                    data=prediction_results.to_csv(index=False).encode("utf-8"),
                    file_name="emotion_predictions.csv", mime="text/csv",
                )
            except Exception as exc:
                st.error(
                    "Prediction failed. Check that the prediction CSV has the same feature columns as the training CSV."
                )
                st.exception(exc)

    st.subheader("8. Download All Outputs")
    zip_bytes = build_download_zip(
        results_df, report_texts, cm_images, acc_image,
        predictions_df=st.session_state.prediction_results,
    )
    st.download_button(
        "Download full result ZIP",
        data=zip_bytes,
        file_name=f"eeg_emotion_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
        mime="application/zip",
    )

else:
    st.warning("Click **Run Training + Analysis** first. After training, the prediction section will appear.")