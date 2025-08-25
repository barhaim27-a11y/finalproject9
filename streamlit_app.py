import streamlit as st
import pandas as pd, numpy as np
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
import tempfile, json

import config
import model_pipeline as mp

st.set_page_config(page_title="Parkinsons – Pro (Tabs)", layout="wide")

# --- Minimal theming via CSS ---
st.markdown('''
<style>
:root { --radius: 16px; }
.block-container { padding-top: 1.5rem; }
div[data-testid="stMetricValue"] { font-weight: 700; }
.stButton>button { border-radius: var(--radius); padding: 0.6rem 1.0rem; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; padding: 0.75rem 1rem; }
.stTabs [data-baseweb="tab-highlight"] { background: rgba(0,0,0,0.05); border-radius: var(--radius); }
.card { background: white; padding: 1rem; border-radius: var(--radius); box-shadow: 0 2px 12px rgba(0,0,0,0.05); }
</style>
''', unsafe_allow_html=True)

st.title("🧪 Parkinsons – ML App (Pro, Tabs)")
st.caption("חלוקה ללשוניות: Data/EDA • Results & Compare • Predict • Train New")

# Sidebar – global options
st.sidebar.header("Global Settings")
model_options = ["LogisticRegression","RandomForest","SVC","XGBoost","MLP","KerasNN"]
default_model = config.DEFAULT_MODEL if config.DEFAULT_MODEL in model_options else "XGBoost"
compare_models = st.sidebar.multiselect("Models to compare", model_options, default=[default_model, "RandomForest", "LogisticRegression"])
do_cv = st.sidebar.checkbox("Run Cross-Validation", value=True)
do_tune = st.sidebar.checkbox("Run GridSearch Tuning", value=True)

# Helper: editable params for a single model
def edit_params(model_name: str):
    params = config.DEFAULT_PARAMS.get(model_name, {}).copy()
    st.subheader(f"⚙️ Parameters – {model_name}")
    cols = st.columns(3)
    edited = {}
    i = 0
    for k, v in params.items():
        with cols[i % 3]:
            if isinstance(v, bool): edited[k] = st.checkbox(k, value=v, key=f"{model_name}_{k}")
            elif isinstance(v, int): edited[k] = st.number_input(k, value=int(v), step=1, key=f"{model_name}_{k}")
            elif isinstance(v, float): edited[k] = st.number_input(k, value=float(v), key=f"{model_name}_{k}")
            else: edited[k] = st.text_input(k, value=str(v), key=f"{model_name}_{k}")
        i += 1
    return edited

# Load data (auto-create if missing)
df = mp.load_data(config.TRAIN_DATA_PATH)

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data & EDA", "🏁 Results & Compare", "🔮 Predict", "🛠️ Train New"])

with tab1:
    st.subheader("Dataset")
    st.write("Shape:", df.shape)
    st.dataframe(df.head(20), use_container_width=True)

    # EDA expander
    with st.expander("🔎 EDA (expand)", expanded=False):
        features = config.FEATURES; target = config.TARGET
        left, right = st.columns([1.2, 1])
        with left:
            st.write("**Missing values (top 20):**")
            st.dataframe(df[features + [target]].isna().sum().sort_values(ascending=False).head(20))
            st.write("**Descriptive stats:**")
            st.dataframe(df[features].describe().T)
        with right:
            st.write("**Class balance:**")
            cls = df[target].value_counts().rename({0:"No-PD", 1:"PD"})
            st.metric("Samples", int(df.shape[0]))
            st.bar_chart(cls)

        st.write("**Correlation heatmap:**")
        corr = df[features + [target]].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8,6)); sns.heatmap(corr, ax=ax, cmap="vlag", center=0)
        st.pyplot(fig)

        key_feats = [f for f in ["MDVP:Fo(Hz)","MDVP:Jitter(%)","MDVP:Shimmer","HNR","RPDE","DFA","PPE"] if f in features]
        st.write("**Feature distributions by class (selected):**")
        cols = st.columns(3)
        for i, f in enumerate(key_feats):
            with cols[i % 3]:
                fig, ax = plt.subplots(figsize=(4,3))
                sns.kdeplot(data=df, x=f, hue=target, common_norm=False, fill=True, alpha=0.3, ax=ax)
                ax.set_title(f); st.pyplot(fig)

with tab2:
    st.subheader("Train, Evaluate & Compare")
    # Left: choose single model to tune; Right: metrics & plots
    left, right = st.columns([1, 1])
    with left:
        single_model = st.selectbox("Model to train now", model_options, index=model_options.index(default_model))
        single_params = edit_params(single_model)
        if st.button("🚀 Train selected model"):
            res = mp.train_model(config.TRAIN_DATA_PATH, model_name=single_model, model_params=single_params, do_cv=do_cv, do_tune=do_tune, artifact_tag=single_model)
            if not res.get("ok"):
                st.error("\n".join(res.get("errors", [])))
            else:
                st.success(f"Candidate saved: {res['candidate_path']}")
                st.session_state[f"metrics_{single_model}"] = res["val_metrics"]
                st.session_state[f"curves_{single_model}"] = res["curves"]
                st.session_state["last_trained_model"] = single_model

        st.markdown("---")
        st.write("Or train & compare multiple models (uses default params + optional GridSearch):")
        if st.button("🏁 Train & Compare (selected list)"):
            leaderboard = []
            for m in compare_models:
                params = config.DEFAULT_PARAMS.get(m, {})
                res = mp.train_model(config.TRAIN_DATA_PATH, model_name=m, model_params=params, do_cv=do_cv, do_tune=do_tune, artifact_tag=m)
                if res.get("ok"):
                    row = res["val_metrics"].copy(); row["model_name"] = m; row["candidate_path"] = res["candidate_path"]
                    leaderboard.append(row)
                    st.session_state[f"metrics_{m}"] = res["val_metrics"]
            if leaderboard:
                df_lb = pd.DataFrame(leaderboard).sort_values("roc_auc", ascending=False)
                st.session_state["leaderboard"] = df_lb
                st.success("Comparison complete")
            else:
                st.warning("No models trained.")

    with right:
        # Leaderboard + plots
        if "leaderboard" in st.session_state:
            st.write("**Leaderboard (validation):**")
            st.dataframe(st.session_state["leaderboard"], use_container_width=True)
            best_row = st.session_state["leaderboard"].iloc[0]
            st.info(f"Best so far: **{best_row['model_name']}** (ROC-AUC={best_row['roc_auc']:.3f})")
            if st.button("⭐ Save best as production"):
                # find candidate path
                # We stored candidate as models/candidate_{model}.joblib
                cand_path = f"models/candidate_{best_row['model_name']}.joblib"
                try:
                    msg = mp.promote_model_to_production(cand_path)
                    st.success(msg)
                except Exception as e:
                    st.error(str(e))
        else:
            st.caption("Train & Compare to populate the leaderboard.")

        # Show plots for last trained model (using saved artifacts with tag)
        if "last_trained_model" in st.session_state:
            mname = st.session_state["last_trained_model"]
            tag = mname
            for p,cap in [(f"assets/roc_{tag}.png","ROC"),(f"assets/pr_{tag}.png","PR"),(f"assets/cm_{tag}.png","Confusion Matrix")]:
                if Path(p).exists(): st.image(p, caption=f"{cap} – {mname}")
        else:
            st.caption("Plots will appear here after training.")

with tab3:
    st.subheader("Predict using the **current best** (production) model")
    if mp.has_production():
        # Predict on existing dataset (preview)
        feats = df[config.FEATURES]
        preds = mp.predict_with_production(feats)
        st.write("Preview (first 15 predictions):")
        st.dataframe(preds.head(15), use_container_width=True)
    else:
        st.warning("No production model found yet. Go to 'Results & Compare' and save a best model first.")

    st.markdown("### Upload CSV for batch prediction")
    up = st.file_uploader("CSV with *feature* columns only (no 'name'/'status')", type=["csv"], key="pred_batch")
    if st.button("Run batch predictions"):
        if up is None:
            st.error("Please upload a CSV.")
        else:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(up.read()); tmp_path = tmp.name
                out = mp.batch_predict(tmp_path)
                st.dataframe(out.head(30), use_container_width=True)
                st.download_button("Download predictions CSV", data=out.to_csv(index=False), file_name="predictions.csv", mime="text/csv")
            except Exception as e:
                st.error(str(e))

    st.markdown("### Manual single prediction")
    with st.form("manual_single"):
        cols = st.columns(3)
        values = {}
        for i, feat in enumerate(config.FEATURES):
            with cols[i % 3]:
                values[feat] = st.number_input(feat, value=float(df[feat].median()), format="%.6f")
        submitted = st.form_submit_button("Predict single")
        if submitted:
            try:
                one = pd.DataFrame([values])
                pred_df = mp.predict_with_production(one)
                st.success(f"Prediction: {int(pred_df['pred'].iloc[0])} | PD probability: {float(pred_df['proba_PD'].iloc[0]):.3f}")
            except Exception as e:
                st.error(str(e))

with tab4:
    st.subheader("Train a new model with **additional data**")
    st.caption("Upload CSV with the same schema (must include all feature columns and the target 'status').")
    up_new = st.file_uploader("Upload training CSV", type=["csv"], key="train_new")
    new_model = st.selectbox("Choose model", model_options, index=model_options.index(default_model), key="new_model_sel")
    new_params = edit_params(new_model)
    if st.button("🛠️ Train on uploaded data"):
        if up_new is None:
            st.error("Please upload a CSV.")
        else:
            try:
                df_new = pd.read_csv(up_new)
                # Temporarily save and train
                tmp_path = "data/_uploaded_train.csv"
                df_new.to_csv(tmp_path, index=False)
                res_new = mp.train_model(tmp_path, model_name=new_model, model_params=new_params, do_cv=do_cv, do_tune=do_tune, artifact_tag=f"upload_{new_model}")
                if not res_new.get("ok"):
                    st.error("\n".join(res_new.get("errors", [])))
                else:
                    st.success("New candidate trained on uploaded data.")
                    st.json(res_new["val_metrics"])
                    if mp.has_production():
                        mets_prod = mp.evaluate_model(config.MODEL_PATH, data_path=tmp_path, artifact_tag="prod_eval")["metrics"]
                        st.write("Production metrics on the same uploaded data:")
                        st.json(mets_prod)
                        better = res_new["val_metrics"]["roc_auc"] > mets_prod["roc_auc"]
                        st.info(f"Is new better than current production by ROC-AUC? **{better}**")
                    if st.button("⭐ Promote uploaded-data model as new best"):
                        msg = mp.promote_model_to_production("models/candidate_upload_%s.joblib" % new_model)
                        st.success(msg)
            except Exception as e:
                st.error(str(e))

st.markdown("---")
st.caption("Theme & UI enhanced • Tabs workflow • Leaderboard • Auto-create data if missing")
