import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ---- PAGE CONFIG ----
st.set_page_config(page_title="AI Car Oracle", layout="wide")

# ---- FULL NEON LIGHTING (NO BORDERS) CSS ----
st.markdown("""
    <style>
    /* 1. Dark Matrix Background */
    .stApp {
        background: #000000;
        background-image: radial-gradient(#112233 1.5px, transparent 1.5px);
        background-size: 40px 40px;
    }

    /* 2. FULL LIGHTING TITLE (Blinking & Glowing) */
    .hero-title {
        font-family: 'Courier New', monospace;
        font-size: 60px;
        font-weight: 900;
        color: #00FFFF;
        text-align: center;
        text-shadow: 0 0 20px #00FFFF, 0 0 40px #00FFFF, 0 0 80px #00FFFF;
        margin-bottom: 40px;
        animation: neonBlink 1.5s infinite alternate;
    }
    @keyframes neonBlink {
        from { opacity: 1; text-shadow: 0 0 20px #00FFFF, 0 0 40px #00FFFF; }
        to { opacity: 0.7; text-shadow: 0 0 40px #00FFFF, 0 0 80px #00FFFF, 0 0 120px #00FFFF; }
    }

    /* 3. CARDS WITH NO BORDERS - ONLY HIGH LIGHTING */
    [data-testid="stVerticalBlock"] > div {
        background: rgba(0, 255, 255, 0.03) !important; /* Extremely subtle body */
        border: none !important; /* Box lining removed */
        padding: 30px !important;
        border-radius: 25px !important;
        transition: 0.5s ease;
        /* Initial soft glow */
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.1);
        margin-bottom: 25px !important;
    }

    /* 4. MOUSE HOVER - FULL LIGHTING EXPLOSION */
    [data-testid="stVerticalBlock"] > div:hover {
        background: rgba(0, 255, 255, 0.08) !important;
        box-shadow: 0 0 50px #FF0000, 0 0 100px rgba(0, 255, 255, 0.3) !important;
        transform: translateY(-10px) scale(1.02);
    }

    /* 5. ROCKET BUTTON (FULL GLOW) */
    .stButton>button {
        width: 100% !important;
        background: #00FFFF !important; /* Solid color for maximum light */
        color: #000 !important;
        font-size: 26px !important;
        font-weight: 900 !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 20px !important;
        box-shadow: 0 0 30px #00FFFF;
        transition: 0.4s;
        animation: pulseLight 2s infinite;
    }
    @keyframes pulseLight {
        0% { box-shadow: 0 0 20px #00FFFF; }
        50% { box-shadow: 0 0 60px #00FFFF, 0 0 100px rgba(0, 255, 255, 0.5); }
        100% { box-shadow: 0 0 20px #00FFFF; }
    }
    .stButton>button:hover {
        transform: scale(1.05);
        filter: brightness(1.2);
    }

    /* Input Glow */
    input, select, .stSelectbox div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        color: #00FFFF !important;
        border: none !important;
        border-bottom: 2px solid rgba(0, 255, 255, 0.2) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ---- TITLE ----
st.markdown('<div class="hero-title">🚘 CAR PRICE PREDICTION 🚘</div>', unsafe_allow_html=True)

# Load Model
try:
    model = joblib.load("ridge_model.pkl")
except:
    st.error("Model 'ridge_model.pkl' missing!")

# ---- UI LAYOUT ----
col1, col2 = st.columns(2)
with col1:
    st.markdown("<h3 style='color:#00FFFF; text-shadow: 0 0 10px #00FFFF;'>⚡ SYSTEM SPECS</h3>", unsafe_allow_html=True)
    symboling = st.selectbox("Symboling", [-3, -2, -1, 0, 1, 2, 3])
    carbody = st.selectbox("Car Body", ["sedan", "hatchback", "wagon", "hardtop"])
    drivewheel = st.selectbox("Drive Wheel", ["fwd", "rwd", "4wd"])
    enginelocation = st.selectbox("Engine Location", ["front", "rear"])
    wheelbase = st.number_input("Wheelbase", 80.0, 120.0, 95.0)
    carlength = st.number_input("Car Length", 140.0, 210.0, 170.0)

with col2:
    st.markdown("<h3 style='color:#00FFFF; text-shadow: 0 0 10px #00FFFF;'>🔥 POWER CORE</h3>", unsafe_allow_html=True)
    carwidth = st.number_input("Car Width", 60.0, 80.0, 65.0)
    carheight = st.number_input("Car Height", 45.0, 60.0, 52.0)
    enginetype = st.selectbox("Engine Type", ["ohc", "ohcf", "ohcv", "dohc", "l", "rotor"])
    cylindernumber = st.selectbox("Cylinders", ["two", "three", "four", "five", "six", "eight", "twelve"])
    enginesize = st.number_input("Engine Size", 50, 350, 120)
    horsepower = st.number_input("Horsepower", 40, 300, 100)
    citympg = st.number_input("City MPG", 10, 60, 25)

st.markdown("<br><br>", unsafe_allow_html=True)

# ---- PREDICTION LOGIC ----
if st.button("CHECK PRICE"):
    input_dict = {
        "symboling": symboling, "carbody": carbody, "drivewheel": drivewheel,
        "enginelocation": enginelocation, "wheelbase": wheelbase, "carlength": carlength,
        "carwidth": carwidth, "carheight": carheight, "enginetype": enginetype,
        "cylindernumber": cylindernumber, "enginesize": enginesize, "horsepower": horsepower,
        "citympg": citympg
    }
    
    input_df = pd.DataFrame([input_dict])
    input_df = pd.get_dummies(input_df)
    
    expected = model.n_features_in_
    while input_df.shape[1] < expected:
        input_df[f"f_{input_df.shape[1]}"] = 0
    input_df = input_df.iloc[:, :expected]

    prediction = model.predict(input_df)[0]

    # Display Result with Explosive Glow
    st.markdown(f"""
        <div style="background: rgba(0, 255, 255, 0.1); border-radius: 30px; padding: 40px; text-align: center; box-shadow: 0 0 80px #00FFFF;">
            <h2 style="color: #00FFFF; margin: 0; text-shadow: 0 0 10px #00FFFF;">ESTIMATED VALUE</h2>
            <h1 style="color: white; font-size: 80px; margin: 0; text-shadow: 0 0 30px #fff;">₹ {round(prediction, 2):,}</h1>
        </div>
    """, unsafe_allow_html=True)
    st.balloons()

