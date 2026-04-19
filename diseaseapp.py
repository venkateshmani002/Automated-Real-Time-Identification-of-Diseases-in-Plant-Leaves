import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
from datetime import datetime
import io

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Plant Disease Detection", layout="centered")

# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "users" not in st.session_state:
    st.session_state.users = {}
if "login_history" not in st.session_state:
    st.session_state.login_history = []
if "prediction_count" not in st.session_state:
    st.session_state.prediction_count = 0


# -------------------------------------------------
# SIMPLE REPORT GENERATOR
# -------------------------------------------------
def generate_report(text):
    buffer = io.BytesIO()
    buffer.write(text.encode("utf-8"))
    buffer.seek(0)
    return buffer


# -------------------------------------------------
# AUTH FUNCTIONS
# -------------------------------------------------
def login():
    st.subheader("🔐 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username in st.session_state.users and st.session_state.users[username] == password:
            st.session_state.logged_in = True
            st.session_state.current_user = username
            st.session_state.login_history.append({
                "User": username,
                "Login Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            })
            st.success("Login Successful")
            st.rerun()
        else:
            st.error("Invalid Username or Password")


def register():
    st.subheader("📝 Register")
    new_user = st.text_input("Create Username")
    new_pass = st.text_input("Create Password", type="password")

    if st.button("Register"):
        if new_user in st.session_state.users:
            st.warning("User already exists")
        else:
            st.session_state.users[new_user] = new_pass
            st.success("Registration Successful! Please Login.")


# -------------------------------------------------
# LOGIN PAGE
# -------------------------------------------------
if not st.session_state.logged_in:

    st.title("🌱 Plant Disease Detection System")
    choice = st.radio("Select Option", ["Login", "Register"])

    if choice == "Login":
        login()
    else:
        register()

# -------------------------------------------------
# MAIN DASHBOARD
# -------------------------------------------------
else:

    st.sidebar.title("📊 Dashboard Menu")

    language = st.sidebar.selectbox(
        "🌐 Select Language / மொழி தேர்வு",
        ["English", "தமிழ்"]
    )

    menu = st.sidebar.radio(
        "Navigate",
        ["Dashboard", "Plant Disease Prediction", "User Statistics", "Login History", "Logout"]
    )

    # ---------------- DASHBOARD ----------------
    if menu == "Dashboard":
        st.title("🏠 Home Dashboard")
        st.write(f"👋 Welcome **{st.session_state.current_user}**")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Users", len(st.session_state.users))
        col2.metric("Predictions Used", st.session_state.prediction_count)
        col3.metric("Total Logins", len(st.session_state.login_history))

    # ---------------- PREDICTION ----------------
    elif menu == "Plant Disease Prediction":

        if language == "English":
            st.title("🌿 Plant Disease Prediction System")
        else:
            st.title("🌿 தாவர நோய் கண்டறிதல் அமைப்பு")

        @st.cache_resource
        def load_model():
            return tf.keras.models.load_model("plant_disease_mobilenetv2.h5")

        model = load_model()

        CLASS_INDEX_TO_NAME = {
            0: ("Healthy Leaf", "ஆரோக்கியமான இலை"),
            1: ("Mango Healthy", "மாம்பழம் ஆரோக்கியம்"),
            2: ("Mango Powdery Mildew", "மாம்பழம் பவுடரி மில்டியூ"),
            3: ("Mango Sooty Mould", "மாம்பழம் சூட்டி பூஞ்சை"),
            4: ("Potato Early Blight", "உருளைக்கிழங்கு எர்லி பிளைட்"),
            5: ("Potato Late Blight", "உருளைக்கிழங்கு லேட் பிளைட்"),
            6: ("Potato Healthy", "உருளைக்கிழங்கு ஆரோக்கியம்"),
            7: ("Rose Rust", "ரோஜா ரஸ்ட்"),
            8: ("Rose Sawfly", "ரோஜா சாஃப்லை"),
            9: ("Apple Rust", "ஆப்பிள் ரஸ்ட்"),
            10: ("Apple Scab", "ஆப்பிள் ஸ்கேப்"),
            11: ("Apple Healthy", "ஆப்பிள் ஆரோக்கியம்")
        }

        TREATMENTS = {
            "Healthy Leaf": ("No treatment needed.", "சிகிச்சை தேவையில்லை."),
            "Mango Healthy": ("No treatment required.", "சிகிச்சை தேவையில்லை."),
            "Mango Powdery Mildew": ("Apply sulfur-based fungicide.", "சல்பர் பூஞ்சைநாசினி தெளிக்கவும்."),
            "Mango Sooty Mould": ("Control insects and clean leaves.", "பூச்சிகளை கட்டுப்படுத்தி இலைகளை சுத்தம் செய்யவும்."),
            "Potato Early Blight": ("Use copper fungicide.", "செம்பு பூஞ்சைநாசினி பயன்படுத்தவும்."),
            "Potato Late Blight": ("Apply systemic fungicide.", "சிஸ்டமிக் பூஞ்சைநாசினி பயன்படுத்தவும்."),
            "Potato Healthy": ("No treatment needed.", "சிகிச்சை தேவையில்லை."),
            "Rose Rust": ("Spray fungicide weekly.", "வாரத்திற்கு ஒரு முறை பூஞ்சைநாசினி தெளிக்கவும்."),
            "Rose Sawfly": ("Use neem oil spray.", "வேப்பெண்ணெய் தெளிக்கவும்."),
            "Apple Rust": ("Apply fungicide.", "பூஞ்சைநாசினி தெளிக்கவும்."),
            "Apple Scab": ("Prune branches and spray fungicide.", "கிளைகளை வெட்டி பூஞ்சைநாசினி தெளிக்கவும்."),
            "Apple Healthy": ("No treatment required.", "சிகிச்சை தேவையில்லை.")
        }

        option = st.radio("Select Image Source", ["Upload Image", "Open Webcam"])
        image = None

        if option == "Upload Image":
            uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])
            if uploaded_file:
                image = Image.open(uploaded_file).convert("RGB")

        elif option == "Open Webcam":
            camera_image = st.camera_input("Capture Leaf Image")
            if camera_image:
                image = Image.open(camera_image).convert("RGB")

        if image:
            st.image(image, use_column_width=True)

            img = image.resize((224, 224))
            img_array = np.array(img).astype("float32") / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            if st.button("🔍 Predict Disease"):

                preds = model.predict(img_array)
                class_index = int(np.argmax(preds))
                confidence = float(np.max(preds)) * 100

                english_name, tamil_name = CLASS_INDEX_TO_NAME[class_index]
                disease_name = english_name if language == "English" else tamil_name

                treatment_en, treatment_ta = TREATMENTS[english_name]
                treatment_text = treatment_en if language == "English" else treatment_ta

                st.success(f"Prediction: {disease_name}")

                if "Healthy" in english_name:
                    st.markdown("<h4 style='color:green;'>🟢 Healthy</h4>", unsafe_allow_html=True)
                    st.markdown(
                        f"<p style='color:green; font-weight:bold;'>{treatment_text}</p>",
                        unsafe_allow_html=True
                    )
                    status = "Healthy"
                else:
                    st.markdown("<h4 style='color:red;'>🔴 Diseased</h4>", unsafe_allow_html=True)
                    st.markdown(
                        f"<p style='color:red; font-weight:bold;'>{treatment_text}</p>",
                        unsafe_allow_html=True
                    )
                    status = "Diseased"

                st.write(f"Confidence: {confidence:.2f}%")

                # 📄 Download Report
                report_text = f"""
Plant Disease Detection Report

User: {st.session_state.current_user}
Disease: {disease_name}
Status: {status}
Confidence: {confidence:.2f}%

Recommended Treatment:
{treatment_text}
"""

                report_file = generate_report(report_text)

                st.download_button(
                    label="📄 Download Report",
                    data=report_file,
                    file_name="plant_disease_report.txt",
                    mime="text/plain"
                )
 # -------------------------------------------------
    # USER STATISTICS
    # -------------------------------------------------
    elif menu == "User Statistics":
        st.title("📈 User Statistics")

        st.write("👥 **Total Registered Users:**", len(st.session_state.users))
        st.write("🌿 **Total Predictions Used:**", st.session_state.prediction_count)

        if st.session_state.users:
            st.subheader("Registered Users")
            st.table([[u] for u in st.session_state.users.keys()])

    # -------------------------------------------------
    # LOGIN HISTORY
    # -------------------------------------------------
    elif menu == "Login History":
        st.title("🕒 Login History")

        if st.session_state.login_history:
            st.table(st.session_state.login_history)
        else:
            st.info("No login history available")

    elif menu == "Logout":
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.success("Logged out successfully")
        st.rerun()
