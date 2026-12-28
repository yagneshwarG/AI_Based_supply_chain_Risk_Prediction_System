
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import os
import pandas as pd

@st.cache_data
def load_data():
    path = os.path.join(
        os.path.dirname(__file__),
        "data",
        "raw",
        "SCMS_Delivery_History_Dataset.csv"
    )
    data = pd.read_csv(path)
    return data
# -------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Supply Chain Risk Prediction",
    page_icon="📦",
    layout="wide"
)

ROOT = os.path.dirname(os.path.abspath(__file__))

# -------------------------------
# 2. LOAD DATA AND MODELS
# -------------------------------

@st.cache_data
def load_data():

    path = os.path.join(
        ROOT,
        "data",
        "raw",
        "SCMS_Delivery_History_Dataset.csv"
    )

    if not os.path.exists(path):
        st.error(f"Dataset not found: {path}")
        st.write("Available files:", os.listdir(ROOT))
        st.stop()

    data = pd.read_csv(path)

    for col in [
        "Scheduled Delivery Date",
        "Delivered to Client Date",
        "Delivery Recorded Date"
    ]:
        data[col] = pd.to_datetime(
            data[col],
            format="%d-%b-%y",
            errors="coerce"
        )

    data["Delay_Days"] = (
        data["Delivered to Client Date"] -
        data["Scheduled Delivery Date"]
    ).dt.days

    data["Late_Delivery"] = (
        data["Delay_Days"] > 0
    ).astype(int)

    return data


@st.cache_resource
def load_models():
    path = os.path.join(ROOT, "models")

    return {
        "Decision Tree": joblib.load(
            os.path.join(path, "decision_tree_model.pkl")
        ),
        "Random Forest": joblib.load(
            os.path.join(path, "random_forest_model.pkl")
        ),
        "Logistic Regression": joblib.load(
            os.path.join(path, "logistic_regression_model.pkl")
        )
    }


df = load_data()
models = load_models()

# -------------------------------
# 3. SIDEBAR
# -------------------------------

st.sidebar.title("📦 Supply Chain AI")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Predict Shipment Risk", "Risk Analytics"]
)

st.sidebar.caption("AI-Based Supply Chain Risk Prediction System")

# -------------------------------
# 4. OVERVIEW
# -------------------------------

if page == "Overview":

    st.title("Supply Chain Risk Dashboard")
    st.write("Historical shipment performance and delivery insights.")

    total = len(df)
    late = int(df["Late_Delivery"].sum())
    on_time = total - late
    late_rate = (late / total) * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Shipments", f"{total:,}")
    c2.metric("Late Shipments", f"{late:,}")
    c3.metric("On-Time Shipments", f"{on_time:,}")
    c4.metric("Late Delivery Rate", f"{late_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Delivery Status")

        status = pd.DataFrame({
            "Status": ["On-Time", "Late"],
            "Shipments": [on_time, late]
        })

        fig = px.pie(
            status,
            names="Status",
            values="Shipments",
            hole=0.55
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Shipment Mode Performance")

        mode_data = (
            df.groupby("Shipment Mode", dropna=False)
            ["Late_Delivery"]
            .agg(["mean", "count"])
            .reset_index()
        )

        mode_data["Late Rate (%)"] = mode_data["mean"] * 100

        fig = px.bar(
            mode_data,
            x="Shipment Mode",
            y="Late Rate (%)",
            text_auto=".2f",
            title="Late Delivery Rate by Shipment Mode"
        )

        st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# 5. SHIPMENT RISK PREDICTION
# -------------------------------

elif page == "Predict Shipment Risk":

    st.title("🔍 Predict Shipment Risk")
    st.write("Enter shipment information to predict its delivery risk.")

    categorical_columns = [
        "Country",
        "Shipment Mode",
        "Vendor",
        "Manufacturing Site",
        "Product Group",
        "Sub Classification",
        "Fulfill Via",
        "Vendor INCO Term"
    ]

    def get_options(column):
        return sorted(
            df[column].dropna().astype(str).unique().tolist()
        )

    with st.form("shipment_form"):

        st.subheader("Shipment Information")

        col1, col2 = st.columns(2)

        with col1:
            country = st.selectbox(
                "Country", get_options("Country")
            )

            shipment_mode = st.selectbox(
                "Shipment Mode", get_options("Shipment Mode")
            )

            vendor = st.selectbox(
                "Vendor", get_options("Vendor")
            )

            manufacturing_site = st.selectbox(
                "Manufacturing Site",
                get_options("Manufacturing Site")
            )

            product_group = st.selectbox(
                "Product Group", get_options("Product Group")
            )

        with col2:
            sub_classification = st.selectbox(
                "Sub Classification",
                get_options("Sub Classification")
            )

            fulfill_via = st.selectbox(
                "Fulfill Via", get_options("Fulfill Via")
            )

            inco_term = st.selectbox(
                "Vendor INCO Term",
                get_options("Vendor INCO Term")
            )

            quantity = st.number_input(
                "Line Item Quantity", min_value=0.0, value=100.0
            )

            weight = st.number_input(
                "Weight (Kilograms)", min_value=0.0, value=100.0
            )

        scheduled_date = st.date_input(
            "Scheduled Delivery Date"
        )

        selected_model = st.selectbox(
            "Choose ML Model",
            list(models.keys())
        )

        submitted = st.form_submit_button(
            "Predict Shipment Risk",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Country": country,
            "Shipment Mode": shipment_mode,
            "Vendor": vendor,
            "Manufacturing Site": manufacturing_site,
            "Product Group": product_group,
            "Sub Classification": sub_classification,
            "Fulfill Via": fulfill_via,
            "Vendor INCO Term": inco_term,
            "Line Item Quantity": quantity,
            "Weight (Kilograms)": weight,
            "Scheduled_Year": scheduled_date.year,
            "Scheduled_Month": scheduled_date.month,
            "Scheduled_Day": scheduled_date.day,
            "Scheduled_Weekday": scheduled_date.weekday()
        }])

        model = models[selected_model]

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]
        late_index = list(model.classes_).index(1)
        probability = probabilities[late_index] * 100

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Predicted Status: Late Delivery")
        else:
            st.success("✅ Predicted Status: On-Time Delivery")

        c1, c2 = st.columns(2)

        c1.metric("Estimated Late Probability", f"{probability:.2f}%")
        c2.metric("Selected Model", selected_model)

        st.caption(
            "Probability is the model's estimated score, "
            "not a guaranteed delivery outcome."
        )

# -------------------------------
# 6. RISK ANALYTICS
# -------------------------------

elif page == "Risk Analytics":

    st.title("Supply Chain Risk Analytics")

    country_data = (
        df.groupby("Country")
        ["Late_Delivery"]
        .agg(["mean", "count"])
        .reset_index()
    )

    country_data = country_data[country_data["count"] >= 30]
    country_data["Late Rate (%)"] = country_data["mean"] * 100

    st.subheader("Country-wise Delivery Risk")

    country_data = country_data.sort_values(
        "Late Rate (%)", ascending=False
    )

    fig = px.bar(
        country_data.head(15),
        x="Country",
        y="Late Rate (%)",
        text_auto=".2f"
    )

    st.plotly_chart(fig, use_container_width=True)

    vendor_data = (
        df.groupby("Vendor")
        ["Late_Delivery"]
        .agg(["mean", "count"])
        .reset_index()
    )

    vendor_data = vendor_data[vendor_data["count"] >= 50]
    vendor_data["Late Rate (%)"] = vendor_data["mean"] * 100

    st.subheader("Vendor-wise Delivery Risk")

    vendor_data = vendor_data.sort_values(
        "Late Rate (%)", ascending=False
    )

    st.dataframe(
        vendor_data[["Vendor", "count", "Late Rate (%)"]]
        .rename(columns={"count": "Shipments"}),
        use_container_width=True,
        hide_index=True
    )
