import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)
import base64
from pathlib import Path

def set_ui_style_with_image(image_path):
    import base64
    from pathlib import Path

    img_bytes = Path(image_path).read_bytes()
    encoded = base64.b64encode(img_bytes).decode()

    st.markdown(
        f"""
        <style>
        /* ---------- BACKGROUND WITH DARK OVERLAY ---------- */
        .stApp {{
            background-image:
                linear-gradient(rgba(0,0,0,0.45), rgba(0,0,0,0.45)),
                url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        /* ---------- SIDEBAR ---------- */
        section[data-testid="stSidebar"] {{
            background-color: #0f4c75;
        }}

        section[data-testid="stSidebar"] * {{
            color: black !important;
            font-weight: 600;
        }}

        /* ---------- GLASS CONTENT BLOCK  ---------- */
        .glass-box {{
            background: rgba(255, 255, 255, 0.96);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            padding: 30px;
            border-radius: 18px;
            box-shadow: 0 12px 45px rgba(0, 0, 0, 0.35);
            margin-bottom: 30px;
            color: black !important;
        }}

        /* ---------- FORCE TEXT COLOR INSIDE MAIN CONTENT ---------- */
        .glass-box h1,
        .glass-box h2,
        .glass-box h3,
        .glass-box h4,
        .glass-box p,
        .glass-box label,
        .glass-box span,
        .glass-box div {{
            color: black !important;
            font-weight: 500;
        }}

        /* ---------- SELECT BOXES & INPUTS ---------- */
        .stSelectbox div,
        .stTextInput div {{
            background-color: #ffffff !important;
            color: black !important;
        }}

        /* ---------- METRICS ---------- */
        div[data-testid="stMetric"] {{
            background: #ffffff;
            padding: 16px;
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(0,0,0,0.2);
            color: black !important;
        }}

        /* ---------- BUTTONS ---------- */
        .stButton > button {{
            background-color: #1b9aaa;
            color: black !important;
            border-radius: 10px;
            padding: 10px 22px;
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_ui_style_with_image("background.png")



# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="PharmaPredict Analytics",
    page_icon="💊",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("pinnacle_dataset.csv")

df = load_data()

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.title("💊 PharmaPredict Analytics")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Graphs & Calculations", "🔮 Prediction"]
)

# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------
data = df.copy()
encoder = LabelEncoder()

categorical_cols = [
    "Drug_1", "Drug_2",
    "Drug_1_Category", "Drug_2_Category",
    "Interaction_Type"
]

for col in categorical_cols:
    data[col] = encoder.fit_transform(data[col].astype(str))

X = data.drop(columns=["Interaction_Type"])
y = data["Interaction_Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# DECISION TREE MODEL
# --------------------------------------------------
model = DecisionTreeClassifier(max_depth=4,random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

# --------------------------------------------------
# METRICS
# --------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

# ==================================================
# HOME PAGE
# ==================================================
if page == "🏠 Home":

    st.title("💊 PharmaPredict Analytics")

    st.markdown("""
    **PharmaPredict Analytics** is a Machine Learning–based system designed to
    predict **drug–drug interactions** using pharmacokinetic and chemical features.
    A Decision Tree model is used for transparent and interpretable predictions.
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("💊 Total Drugs", pd.concat([df["Drug_1"], df["Drug_2"]]).nunique())
    col2.metric("🔬 Total Combinations", len(df))
    col3.metric("🌳 ML Model", "Decision Tree")

    st.divider()

    st.subheader("📄 Project Report")
    with open("report.pdf", "rb") as f:
        st.download_button("⬇ Download Report", f, "PharmaPredict_Report.pdf")

    st.divider()

    st.subheader("📞 Contact Information")
    st.markdown("""
    **Name:** PharmaPredict Team  
    **Email:** pharmapredict@gmail.com  
    **Phone:** +91 98765 43210
    """)

# ==================================================
# GRAPHS & CALCULATIONS PAGE
# ==================================================
elif page == "📊 Graphs & Calculations":

    st.title("🔮 Graphs & Calculations")

    option = st.sidebar.selectbox(
        "Select Section",
        [
            "📋 Dataset Preview",
            "🧹 Data Quality",
            "📐 Calculations",
            "📈 Graphs",
            "🌳 Decision Tree Visualization",
            "⚙ Hyperparameter Tuning"
        ]
    )

    # ---------------- DATASET ----------------
    if option == "📋 Dataset Preview":
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.subheader("📋 Dataset Preview")
        st.dataframe(df)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- DATA QUALITY ----------------
    elif option == "🧹 Data Quality":
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        col1.metric("Duplicate Rows", df.duplicated().sum())
        col2.metric("Missing Values", df.isnull().sum().sum())
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- CALCULATIONS ----------------
    elif option == "📐 Calculations":
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", round(accuracy, 3))
        col2.metric("Precision", round(precision, 3))
        col3.metric("Recall", round(recall, 3))
        col4.metric("F1 Score", round(f1, 3))

        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(
            confusion_matrix(y_test, y_pred),
            annot=True, cmap="Blues", fmt="d", ax=ax
        )
        st.pyplot(fig)

        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- GRAPHS ----------------
    elif option == "📈 Graphs":

        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.subheader("📈 Graphical Analysis")

        graph_type = st.selectbox(
            "Select Graph Type",
            [
                "Interaction Type Distribution (Bar)",
                "Severity Trend (Line)",
                "Molecular Weight Distribution (Histogram)",
                "Severity Box Plot",
                "Correlation Heatmap",
                "ROC Curve",
                "Feature Importance"
            ]
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- BAR GRAPH ----
        if graph_type == "Interaction Type Distribution (Bar)":
            fig = px.bar(df, x="Interaction_Type", color="Interaction_Type")
            st.plotly_chart(fig, use_container_width=True)

        # ---- LINE GRAPH ----
        elif graph_type == "Severity Trend (Line)":
            fig = px.line(df.sort_values("Severity_Score"), y="Severity_Score")
            st.plotly_chart(fig, use_container_width=True)

        # ---- HISTOGRAM ----
        elif graph_type == "Molecular Weight Distribution (Histogram)":
            fig = px.histogram(df, x="Molecular_Weight_1", nbins=30)
            st.plotly_chart(fig, use_container_width=True)

        # ---- BOX PLOT ----
        elif graph_type == "Severity Box Plot":
            fig = px.box(df, y="Severity_Score")
            st.plotly_chart(fig, use_container_width=True)

        # ---- CORRELATION HEATMAP (FIXED) ----
        elif graph_type == "Correlation Heatmap":
            numeric_df = df.select_dtypes(include="number")
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(numeric_df.corr(), cmap="coolwarm", ax=ax)
            st.pyplot(fig)

        # ---- MULTICLASS ROC CURVE (FIXED) ----
        elif graph_type == "ROC Curve":
            from sklearn.preprocessing import label_binarize
            from sklearn.metrics import roc_curve, auc

            classes = sorted(y_test.unique())
            y_test_bin = label_binarize(y_test, classes=classes)
            y_prob = model.predict_proba(X_test)

            fig, ax = plt.subplots()

            for i, cls in enumerate(classes):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.2f})")

            ax.plot([0, 1], [0, 1], "--")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)

        # ---- FEATURE IMPORTANCE ----
        elif graph_type == "Feature Importance":
            fig = px.bar(
                x=model.feature_importances_,
                y=X.columns,
                orientation="h"
            )
            st.plotly_chart(fig, use_container_width=True)

    # ---------------- DECISION TREE ----------------
    elif option == "🌳 Decision Tree Visualization":
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.subheader("🌳 Decision Tree Structure")

        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(
            model,
            feature_names=X.columns,
            class_names=True,
            filled=True,
            rounded=True,
            ax=ax
        )
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- HYPERPARAMETER TUNING ----------------
    elif option == "⚙ Hyperparameter Tuning":
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)

        params = {
            "max_depth": [3, 4, 5],
            "min_samples_split": [2, 5, 10]
        }

        grid = GridSearchCV(
            DecisionTreeClassifier(random_state=42),
            params,
            cv=3,
            scoring="accuracy"
        )

        grid.fit(X_train, y_train)

        st.json(grid.best_params_)
        st.write("Best Accuracy:", round(grid.best_score_, 3))
        st.markdown('</div>', unsafe_allow_html=True)



# ==================================================
# PREDICTION PAGE (ENHANCED)
# ==================================================
elif page == "🔮 Prediction":

    st.title("🔮 Drug Interaction Prediction")

    col1, col2 = st.columns(2)

    with col1:
        drug1 = st.selectbox("Select Drug 1", sorted(df["Drug_1"].unique()))

    with col2:
        drug2 = st.selectbox("Select Drug 2", sorted(df["Drug_2"].unique()))

    st.divider()

    # ---------------- INFORMATION BUTTON ----------------
    if st.button("ℹ Show Drug Information"):

        st.subheader("📋 Drug 1 Information")
        drug1_info = df[df["Drug_1"] == drug1].head(1)
        st.dataframe(drug1_info.T, use_container_width=True)

        st.subheader("📋 Drug 2 Information")
        drug2_info = df[df["Drug_2"] == drug2].head(1)
        st.dataframe(drug2_info.T, use_container_width=True)

    st.divider()

    # ---------------- PREDICTION ----------------
    if st.button("🧪 Predict Interaction"):

        # Create a realistic input sample
        sample = df[
            (df["Drug_1"] == drug1) &
            (df["Drug_2"] == drug2)
        ]

        if sample.empty:
            st.warning("⚠ This exact drug pair is not present in the dataset. Using average values.")

            sample = df.sample(1)

        sample_encoded = sample.copy()

        for col in categorical_cols:
            sample_encoded[col] = encoder.fit_transform(sample_encoded[col].astype(str))

        sample_encoded = sample_encoded.drop(columns=["Interaction_Type"])

        prediction = model.predict(sample_encoded)[0]

        severity = int(sample["Severity_Score"].mean())

        # ---------------- OUTPUT ----------------
        st.success("✅ Prediction Completed")

        col1, col2 = st.columns(2)

        col1.metric("Predicted Interaction Type", prediction)
        col2.metric("Predicted Severity Score", severity)

        # Risk interpretation
        if severity <= 3:
            st.info("🟢 Low Risk: Drugs can be co-administered safely.")
        elif severity <= 6:
            st.warning("🟠 Moderate Risk: Monitoring is recommended.")
        else:
            st.error("🔴 High Risk: Avoid combination or consult specialist.")
