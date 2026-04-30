import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score



st.set_page_config(page_title="AI Data Analyzer ", layout="wide")
st.title("📊 AI Data Analyzer ")
st.caption("Smart Data Cleaning, EDA & Statistical Analysis System")

# ================== SIDEBAR ==================
st.sidebar.header("📂 Dataset Selection")

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

sample_dataset = st.sidebar.selectbox(
    "Or choose sample dataset",
    ["None", "Student Performance"]
)

def load_sample_data(name):
    if name == "Student Performance":
        return pd.read_csv(r"E:\AIDataAnalyerPro\Data\StudentPerformance.csv")
    return None

# ================== LOAD DATA ==================
if uploaded_file:
    df = pd.read_csv(uploaded_file)
elif sample_dataset != "None":
    df = load_sample_data(sample_dataset)
else:
    df = None

# ================== MAIN PIPELINE ==================
if df is not None:

    # ================== DATA OVERVIEW ==================
    st.subheader("🔍 Dataset Overview")
    st.write("Shape:", df.shape)
    st.write("Columns:", list(df.columns))
    if st.checkbox("Show raw data"):
        st.dataframe(df.head())

    # ================== DATA TYPES ==================
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    st.subheader("🧠 Data Types")
    st.write("Numerical:", list(numerical_cols))
    st.write("Categorical:", list(categorical_cols))

    # ================== PREPROCESSING ==================
    st.subheader("🧹 Data Preprocessing")

    st.write("Missing Values")
    st.dataframe(df.isnull().sum())

    df_clean = df.drop_duplicates()
    st.write(f"Duplicates removed: {df.shape[0] - df_clean.shape[0]}")

    remove_outliers = st.checkbox("Apply Outlier Removal (IQR Method)")

    if remove_outliers and len(numerical_cols) > 0:
        Q1 = df_clean[numerical_cols].quantile(0.25)
        Q3 = df_clean[numerical_cols].quantile(0.75)
        IQR = Q3 - Q1
        mask = ~((df_clean[numerical_cols] < (Q1 - 1.5 * IQR)) |
                 (df_clean[numerical_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
        df_final = df_clean[mask]
        st.write("Outliers removed.")
    else:
        df_final = df_clean.copy()

    st.write("Final dataset shape:", df_final.shape)

    # ================== EDA ==================
    st.subheader("📊 Exploratory Data Analysis")

    if len(numerical_cols) > 0:
        st.write("### Statistical Summary")
        st.dataframe(df_final[numerical_cols].describe())

        st.write("### Histograms")
        for col in numerical_cols:
            fig, ax = plt.subplots()
            ax.hist(df_final[col], bins=30)
            ax.set_title(col)
            st.pyplot(fig)

        st.write("### Boxplots")
        for col in numerical_cols:
            fig, ax = plt.subplots()
            sns.boxplot(y=df_final[col], ax=ax)
            st.pyplot(fig)

    if len(categorical_cols) > 0:
        st.write("### Categorical Distributions")
        for col in categorical_cols:
            fig, ax = plt.subplots()
            df_final[col].value_counts().plot(kind="bar", ax=ax)
            ax.set_title(col)
            st.pyplot(fig)

    if len(numerical_cols) > 1:
        st.write("### Correlation Heatmap")
        fig, ax = plt.subplots()
        sns.heatmap(df_final[numerical_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    # ================== STATISTICAL TESTS ==================
    st.subheader("📐 Statistical Analysis")

    p_value = None

    if len(numerical_cols) > 0:
        selected_col = st.selectbox("Select column for One-Sample t-Test", numerical_cols)
        mu = st.number_input("Enter population mean", value=float(df_final[selected_col].mean()))
        t_stat, p_value = stats.ttest_1samp(df_final[selected_col], mu)
        st.write("t-statistic:", t_stat)
        st.write("p-value:", p_value)

    chi_p = None
    if len(categorical_cols) >= 2:
        col1 = st.selectbox("Categorical Column 1", categorical_cols)
        col2 = st.selectbox("Categorical Column 2", categorical_cols)
        table = pd.crosstab(df_final[col1], df_final[col2])
        chi2, chi_p, _, _ = stats.chi2_contingency(table)
        st.dataframe(table)
        st.write("Chi-Square p-value:", chi_p)
 
    # ================== LINEAR REGRESSION EVALUATION ==================
    st.subheader("📐 Linear Regression Evaluation")

    if len(numerical_cols) >= 2:

        target_col = st.selectbox(
            "Select Target Variable (Dependent Variable)",
            numerical_cols
        )

        df_reg = df_final.copy()
        df_reg = pd.get_dummies(df_reg, drop_first=True)

        X = df_reg.drop(target_col, axis=1)
        y = df_reg[target_col]

        # Handle missing values
        X = X.apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(y, errors="coerce")

        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)

        st.success(f"📈 R² Score (Linear Regression): **{r2:.3f}**")

        st.caption(
            "Linear Regression evaluation with automatic target selection, "
            "mean imputation, and one-hot encoding."
        )

    else:
        st.warning("At least two numerical columns are required for regression.")
    st.info("This regression is for evaluation and relationship analysis, not prediction.")
    
    # ================== AI INSIGHTS ==================
    st.subheader("🤖 Automated Insights")

    insights = [
        f"Dataset contains {df_final.shape[0]} rows and {df_final.shape[1]} columns.",
        f"Numerical features: {len(numerical_cols)} | Categorical features: {len(categorical_cols)}"
    ]

    if p_value is not None:
        insights.append(
            "Statistically significant numerical difference detected."
            if p_value < 0.05
            else "No statistically significant numerical difference detected."
        )

    if chi_p is not None:
        insights.append(
            "Categorical variables are associated."
            if chi_p < 0.05
            else "No categorical association found."
        )

    for i, ins in enumerate(insights, 1):
        st.markdown(f"**{i}.** {ins}")

    # ================== EXPORT ==================
    st.subheader("📥 Download Cleaned Dataset")

    @st.cache_data
    def convert_df(df):
        return df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=convert_df(df_final),
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )
