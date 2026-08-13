import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Placement Package Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv("placement - placement.csv")


# ============================================================
# LOAD FILES
# ============================================================

try:

    model = load_model()
    df = load_data()

except Exception as e:

    st.error("❌ Unable to load project files.")

    st.write(
        "Make sure model.joblib and placement - placement.csv "
        "are in the same folder as chat.py."
    )

    st.exception(e)

    st.stop()


# ============================================================
# CHECK DATASET COLUMNS
# ============================================================

required_columns = ["cgpa", "package"]

for column in required_columns:

    if column not in df.columns:

        st.error(
            f"❌ Required column '{column}' was not found "
            "in the dataset."
        )

        st.write("Available columns:")

        st.write(df.columns.tolist())

        st.stop()


# ============================================================
# MODEL INFORMATION
# ============================================================

X = df[["cgpa"]]
y = df["package"]


# ============================================================
# R2 SCORE
# ============================================================

try:

    r2_score = model.score(X, y)

except Exception:

    r2_score = 0


# ============================================================
# GET MODEL COEFFICIENT AND INTERCEPT
# ============================================================

# IMPORTANT:
# Your model stores coef_ as a multi-dimensional array.
# ravel() safely converts it into a 1-dimensional array.

try:

    slope = float(
        np.asarray(model.coef_).ravel()[0]
    )

    intercept = float(
        np.asarray(model.intercept_).ravel()[0]
    )

except Exception as e:

    slope = 0.0
    intercept = 0.0


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main application */

    .main {
        background-color: #f7f9fc;
    }


    /* Metric styling */

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }


    /* Buttons */

    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
    }


    /* Info boxes */

    .info-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #eff6ff;
        border-left: 4px solid #2563eb;
        margin-bottom: 15px;
    }


    /* Footer */

    .footer {
        text-align: center;
        color: #6b7280;
        padding: 25px;
        font-size: 13px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 Package Predictor")

    st.caption(
        "Machine Learning Dashboard"
    )

    st.divider()

    st.subheader("🤖 Model")

    st.write(
        "**Algorithm:** Simple Linear Regression"
    )

    st.write(
        "**Input:** CGPA"
    )

    st.write(
        "**Output:** Package"
    )

    st.divider()

    st.subheader("📁 Dataset")

    st.write(
        f"Records: **{len(df)}**"
    )

    st.write(
        f"Features: **1**"
    )

    st.divider()

    st.info(
        "This application predicts an estimated "
        "placement package based on CGPA."
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.title("📊 Placement Package Predictor")

st.write(
    "Predict an estimated placement package using "
    "Simple Linear Regression."
)

st.divider()


# ============================================================
# TOP KPI SECTION
# ============================================================

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        label="📚 Dataset Records",
        value=len(df)
    )


with col2:

    st.metric(
        label="🎓 Average CGPA",
        value=f"{df['cgpa'].mean():.2f}"
    )


with col3:

    st.metric(
        label="💰 Average Package",
        value=f"{df['package'].mean():.2f} LPA"
    )


with col4:

    st.metric(
        label="🎯 R² Score",
        value=f"{r2_score:.3f}"
    )


st.divider()


# ============================================================
# APPLICATION TABS
# ============================================================

prediction_tab, analysis_tab, model_tab = st.tabs(
    [
        "🎯 Prediction",
        "📈 Data Analysis",
        "🤖 Model Details"
    ]
)


# ============================================================
# TAB 1
# PREDICTION
# ============================================================

with prediction_tab:

    st.header("🎯 Predict Placement Package")

    st.write(
        "Enter a student's CGPA and the trained model "
        "will estimate the expected placement package."
    )

    st.write("")


    # --------------------------------------------------------
    # INPUT + RESULT COLUMNS
    # --------------------------------------------------------

    input_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )


    # ========================================================
    # INPUT SECTION
    # ========================================================

    with input_col:

        st.subheader("🎓 Student Information")

        cgpa = st.slider(
            "Select CGPA",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.01
        )

        st.write(
            f"Selected CGPA: **{cgpa:.2f} / 10.00**"
        )

        st.write("")

        predict_button = st.button(
            "🚀 Predict Package",
            use_container_width=True
        )


    # ========================================================
    # RESULT SECTION
    # ========================================================

    with result_col:

        st.subheader("🎯 Prediction Result")


        if predict_button:

            try:

                # --------------------------------------------
                # Prepare model input
                # --------------------------------------------

                input_data = np.array(
                    [[cgpa]]
                )


                # --------------------------------------------
                # Make prediction
                # --------------------------------------------

                prediction = model.predict(
                    input_data
                )


                # --------------------------------------------
                # IMPORTANT FIX
                # Safely convert prediction array to scalar
                # --------------------------------------------

                package = float(
                    np.asarray(
                        prediction
                    ).ravel()[0]
                )


                # Don't display negative package

                package = max(
                    package,
                    0
                )


                # --------------------------------------------
                # Display result
                # --------------------------------------------

                st.success(
                    "✅ Prediction generated successfully!"
                )


                st.metric(
                    label="Estimated Placement Package",
                    value=f"₹ {package:.2f} LPA"
                )


                st.write("")

                st.info(
                    f"For a CGPA of **{cgpa:.2f}**, "
                    f"the model predicts approximately "
                    f"**₹ {package:.2f} LPA**."
                )


            except Exception as e:

                st.error(
                    "❌ Prediction failed."
                )

                st.exception(e)


        else:

            st.info(
                "👆 Select your CGPA and click "
                "**Predict Package**."
            )


    # ========================================================
    # PREDICTION GRAPH
    # ========================================================

    if predict_button:

        st.divider()

        st.subheader(
            "📈 CGPA vs Placement Package"
        )

        st.write(
            "The graph shows the training data, "
            "regression line, and your predicted package."
        )


        # ----------------------------------------------------
        # X VALUES FOR REGRESSION LINE
        # ----------------------------------------------------

        x_values = np.linspace(
            df["cgpa"].min(),
            df["cgpa"].max(),
            100
        )


        # ----------------------------------------------------
        # PREDICT Y VALUES
        # IMPORTANT FIX:
        # .ravel() converts prediction into 1D array
        # ----------------------------------------------------

        y_values = model.predict(
            x_values.reshape(-1, 1)
        ).ravel()


        # ----------------------------------------------------
        # USER PREDICTION
        # ----------------------------------------------------

        user_prediction = model.predict(
            np.array([[cgpa]])
        )


        user_prediction = float(
            np.asarray(
                user_prediction
            ).ravel()[0]
        )


        user_prediction = max(
            user_prediction,
            0
        )


        # ----------------------------------------------------
        # CREATE GRAPH
        # ----------------------------------------------------

        fig, ax = plt.subplots(
            figsize=(11, 5.5)
        )


        # Training data

        ax.scatter(
            df["cgpa"],
            df["package"],
            alpha=0.65,
            label="Students"
        )


        # Regression line

        ax.plot(
            x_values,
            y_values,
            linewidth=3,
            label="Regression Line"
        )


        # User prediction

        ax.scatter(
            cgpa,
            user_prediction,
            s=200,
            marker="*",
            label="Your Prediction"
        )


        # Labels

        ax.set_xlabel(
            "CGPA",
            fontsize=11
        )

        ax.set_ylabel(
            "Package (LPA)",
            fontsize=11
        )


        ax.set_title(
            "CGPA vs Placement Package",
            fontsize=14,
            fontweight="bold"
        )


        ax.legend()

        ax.grid(
            alpha=0.25
        )


        st.pyplot(
            fig,
            use_container_width=True
        )


        plt.close(fig)


# ============================================================
# TAB 2
# DATA ANALYSIS
# ============================================================

with analysis_tab:

    st.header("📈 Data Analysis")

    st.write(
        "Explore the relationship and distribution "
        "of CGPA and placement package."
    )


    # ========================================================
    # SCATTER PLOT
    # ========================================================

    st.subheader(
        "📊 CGPA vs Package"
    )


    fig1, ax1 = plt.subplots(
        figsize=(11, 5)
    )


    ax1.scatter(
        df["cgpa"],
        df["package"],
        alpha=0.65
    )


    ax1.set_xlabel(
        "CGPA"
    )

    ax1.set_ylabel(
        "Package (LPA)"
    )


    ax1.set_title(
        "Relationship Between CGPA and Package"
    )


    ax1.grid(
        alpha=0.25
    )


    st.pyplot(
        fig1,
        use_container_width=True
    )


    plt.close(fig1)


    # ========================================================
    # DISTRIBUTION CHARTS
    # ========================================================

    st.divider()

    chart_col1, chart_col2 = st.columns(2)


    # --------------------------------------------------------
    # CGPA DISTRIBUTION
    # --------------------------------------------------------

    with chart_col1:

        st.subheader(
            "🎓 CGPA Distribution"
        )


        fig2, ax2 = plt.subplots(
            figsize=(7, 4)
        )


        ax2.hist(
            df["cgpa"],
            bins=15,
            edgecolor="black",
            alpha=0.75
        )


        ax2.set_xlabel(
            "CGPA"
        )

        ax2.set_ylabel(
            "Number of Students"
        )


        ax2.set_title(
            "Distribution of CGPA"
        )


        ax2.grid(
            alpha=0.20
        )


        st.pyplot(
            fig2,
            use_container_width=True
        )


        plt.close(fig2)


    # --------------------------------------------------------
    # PACKAGE DISTRIBUTION
    # --------------------------------------------------------

    with chart_col2:

        st.subheader(
            "💰 Package Distribution"
        )


        fig3, ax3 = plt.subplots(
            figsize=(7, 4)
        )


        ax3.hist(
            df["package"],
            bins=15,
            edgecolor="black",
            alpha=0.75
        )


        ax3.set_xlabel(
            "Package (LPA)"
        )

        ax3.set_ylabel(
            "Number of Students"
        )


        ax3.set_title(
            "Distribution of Placement Package"
        )


        ax3.grid(
            alpha=0.20
        )


        st.pyplot(
            fig3,
            use_container_width=True
        )


        plt.close(fig3)


    # ========================================================
    # DATASET PREVIEW
    # ========================================================

    st.divider()

    st.subheader(
        "📋 Dataset Preview"
    )


    st.dataframe(
        df,
        use_container_width=True,
        height=400
    )


# ============================================================
# TAB 3
# MODEL DETAILS
# ============================================================

with model_tab:

    st.header(
        "🤖 Machine Learning Model"
    )

    st.write(
        "Details about the Simple Linear Regression "
        "model used by this application."
    )


    # ========================================================
    # MODEL METRICS
    # ========================================================

    model_col1, model_col2, model_col3 = st.columns(3)


    with model_col1:

        st.metric(
            "Algorithm",
            "Linear Regression"
        )


    with model_col2:

        st.metric(
            "Input Feature",
            "CGPA"
        )


    with model_col3:

        st.metric(
            "Target",
            "Package"
        )


    st.divider()


    # ========================================================
    # REGRESSION EQUATION
    # ========================================================

    st.subheader(
        "📐 Regression Equation"
    )


    if intercept >= 0:

        equation = (
            f"Package = "
            f"{slope:.4f} × CGPA + "
            f"{intercept:.4f}"
        )

    else:

        equation = (
            f"Package = "
            f"{slope:.4f} × CGPA - "
            f"{abs(intercept):.4f}"
        )


    st.code(
        equation,
        language="text"
    )


    st.write(
        f"**Slope:** {slope:.6f}"
    )

    st.write(
        f"**Intercept:** {intercept:.6f}"
    )

    st.write(
        f"**R² Score:** {r2_score:.6f}"
    )


    # ========================================================
    # MODEL EXPLANATION
    # ========================================================

    st.divider()

    st.subheader(
        "🧠 How the Model Works"
    )


    st.info(
        "CGPA → Linear Regression Model → Predicted Package"
    )


    st.write(
        """
        Simple Linear Regression tries to find the best
        straight-line relationship between CGPA and
        placement package.

        The model uses CGPA as the input feature and
        package as the target variable.
        """
    )


    # ========================================================
    # DATASET STATISTICS
    # ========================================================

    st.divider()

    st.subheader(
        "📊 Dataset Statistics"
    )


    statistics = df[
        ["cgpa", "package"]
    ].describe().T


    st.dataframe(
        statistics,
        use_container_width=True
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">

        📊 Placement Package Predictor
        <br>
        Simple Linear Regression • Python • Scikit-learn • Streamlit

    </div>
    """,
    unsafe_allow_html=True
)