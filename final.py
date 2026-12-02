"""
Malnutrition Detection using MiVOLO (age + gender) -> height -> weight -> status

Put this file INSIDE your MiVOLO-main\\MiVOLO-main folder (next to demo.py and the
'models' folder), then run:

    C:\\mn\\venv\\Scripts\\python.exe -m streamlit run app_mivolo.py

Flow: choose Upload Image or Live Camera -> click Predict
      MiVOLO gives AGE + GENDER
      -> HEIGHT   (from age+gender reference, or from the camera if you choose that)
      -> WEIGHT   (expected weight, or body-shape estimate, or the real weight you enter)
      -> BMI + nutrition status (only when weight comes from body shape or a real value)
"""
import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"   # lets old MiVOLO model files load
import argparse
import cv2
import numpy as np
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
DETECTOR = os.path.join(BASE, "models", "yolov8x_person_face.pt")
CHECKPOINT = os.path.join(BASE, "models", "mivolo_imbd.pth.tar")

# ---------- WHO-style reference tables (approximate), ages 5..18 ----------
AGES = np.arange(5, 19)
REF = {
    "Boy": {
        "height": np.array([110.0, 116.0, 121.7, 127.3, 132.6, 137.8, 143.1, 149.1, 156.0, 163.2, 169.0, 172.9, 175.2, 176.1]),
        "bmi50": np.array([15.3, 15.3, 15.5, 15.7, 16.0, 16.4, 16.9, 17.5, 18.2, 18.9, 19.6, 20.2, 20.8, 21.3]),
        "bmi_m2": np.array([13.4, 13.4, 13.4, 13.5, 13.7, 14.0, 14.3, 14.8, 15.4, 16.0, 16.5, 16.9, 17.3, 17.7]),
        "bmi_m3": np.array([12.7, 12.6, 12.7, 12.7, 12.9, 13.1, 13.4, 13.8, 14.3, 14.9, 15.4, 15.8, 16.1, 16.5]),
    },
    "Girl": {
        "height": np.array([109.4, 115.1, 120.8, 126.6, 132.5, 138.6, 144.8, 151.2, 156.7, 159.8, 161.7, 162.5, 162.9, 163.1]),
        "bmi50": np.array([15.2, 15.2, 15.4, 15.7, 16.1, 16.6, 17.2, 18.0, 18.8, 19.6, 20.2, 20.7, 21.0, 21.3]),
        "bmi_m2": np.array([13.0, 13.0, 13.0, 13.1, 13.4, 13.7, 14.1, 14.6, 15.2, 15.8, 16.2, 16.5, 16.7, 16.8]),
        "bmi_m3": np.array([12.1, 12.1, 12.1, 12.2, 12.4, 12.7, 13.0, 13.5, 14.0, 14.5, 14.9, 15.2, 15.4, 15.5]),
    },
}


def ref(age, sex, key):
    return float(np.interp(float(np.clip(age, 5, 18)), AGES, REF[sex][key]))


def classify(age, bmi, sex):
    if bmi < ref(age, sex, "bmi_m3"):
        return "Severe Acute Malnutrition"
    if bmi < ref(age, sex, "bmi_m2"):
        return "Moderate Malnutrition (Underweight)"
    med = ref(age, sex, "bmi50")
    if bmi > med * 1.4:
        return "Obese"
    if bmi > med * 1.2:
        return "Overweight"
    return "Normal"


# ---------- MiVOLO: age + gender ----------
@st.cache_resource(show_spinner="Loading MiVOLO model (first time takes a minute)...")
def load_predictor():
    from mivolo.predictor import Predictor
    args = argparse.Namespace(detector_weights=DETECTOR, checkpoint=CHECKPOINT,
                              device="cpu", with_persons=True, disable_faces=False, draw=True)
    return Predictor(args, verbose=False)


def mivolo_age_gender(predictor, img):
    """Returns (annotated_image, age, sex 'Boy'/'Girl', gender_score) for the largest person."""
    det, drawn = predictor.recognize(img)
    best = None
    for i in range(det.n_objects):
        age, gender = det.ages[i], det.genders[i]
        if age is None or gender is None:
            continue
        try:
            b = det.yolo_results.boxes.xyxy[i].tolist()
            area = (b[2] - b[0]) * (b[3] - b[1])
        except Exception:
            area = 0
        try:
            score = det.gender_scores[i]
        except Exception:
            score = None
        if best is None or area > best[0]:
            best = (area, float(age), str(gender), score)
    if best is None:
        return drawn, None, None, None
    _, age, gender, score = best
    sex = "Boy" if gender.lower().startswith("m") else "Girl"
    return drawn, age, sex, score


# ---------- Optional: body measurements from pose (height from camera + body shape) ----------
@st.cache_resource
def get_pose():
    import mediapipe as mp
    return mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2,
                                  enable_segmentation=True, min_detection_confidence=0.5)


def pose_measure(img, age):
    """Returns dict(nose_to_ground_px, fill, pixel_h) or None."""
    import mediapipe as mp
    L = mp.solutions.pose.PoseLandmark
    res = get_pose().process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.pose_landmarks:
        return None
    lm = res.pose_landmarks.landmark
    h = img.shape[0]
    if min(lm[k].visibility for k in (L.NOSE, L.LEFT_HEEL, L.RIGHT_HEEL)) < 0.5:
        return None
    top = [lm[L.NOSE], lm[L.LEFT_EYE], lm[L.RIGHT_EYE]]
    if min(p.y for p in top) < 0.04:
        return None                                   # head cut off
    ground = max(lm[L.LEFT_HEEL].y, lm[L.RIGHT_HEEL].y,
                 lm[L.LEFT_FOOT_INDEX].y, lm[L.RIGHT_FOOT_INDEX].y) * h
    n2g = ground - lm[L.NOSE].y * h
    if n2g <= 10:
        return None
    ratio = float(np.interp(age, [5, 10, 15, 18], [0.88, 0.90, 0.92, 0.93]))
    fill = None
    if res.segmentation_mask is not None:
        fill = float((res.segmentation_mask > 0.5).sum()) / (n2g ** 2)
    return {"pixel_h": n2g / ratio, "fill": fill}


# ---------------- UI ----------------
st.set_page_config(page_title="Malnutrition Detection", layout="wide")
st.title("Malnutrition Detection - Age, Gender, Height & Weight")

st.sidebar.header("Settings")
height_mode = st.sidebar.radio("Height source",
                               ["From age & gender (reference)", "From camera (calibrated setup)"])
if height_mode.startswith("From camera"):
    distance = st.sidebar.slider("Distance person <-> camera (m)", 1.0, 6.0, 3.0, 0.1)
    focal_k = st.sidebar.number_input("Camera calibration factor", 0.3, 4.0, 1.27, 0.01)
use_body = st.sidebar.checkbox("Estimate weight from body shape (needs full-body photo)", value=True)
ref_fill = st.sidebar.number_input("Body-fill reference", 0.05, 0.60, 0.19, 0.005, format="%.3f")
st.sidebar.markdown("**Optional manual values (0 / Auto = automatic)**")
sex_ov = st.sidebar.radio("Gender override", ["Auto", "Boy", "Girl"], horizontal=True)
age_ov = st.sidebar.number_input("Age override (years)", 0, 100, 0)
height_ov = st.sidebar.number_input("Height override (cm)", 0.0, 250.0, 0.0)
weight_in = st.sidebar.number_input("Actual weight (kg)", 0.0, 200.0, 0.0)

mode = st.radio("Input mode", ["Upload Image", "Live Camera (Capture)"], horizontal=True)

img = None
if mode == "Upload Image":
    up = st.file_uploader("Select an image", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
else:
    cam = st.camera_input("Camera")
    if cam:
        img = cv2.imdecode(np.frombuffer(cam.getvalue(), np.uint8), cv2.IMREAD_COLOR)

if img is not None:
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Selected image", width=350)

    if st.button("Predict", type="primary"):
        with st.spinner("Detecting age and gender..."):
            drawn, age, sex, score = mivolo_age_gender(load_predictor(), img)

        info = {"drawn": drawn}
        if age_ov > 0:
            age = float(age_ov)
        if sex_ov != "Auto":
            sex = sex_ov

        if age is None or sex is None:
            info["error"] = ("MiVOLO could not find a person/face. Use a clear photo, "
                             "or set the age and gender overrides in the sidebar.")
        else:
            age_i = int(round(age))
            pose = pose_measure(img, age_i) if (use_body or height_mode.startswith("From camera")) else None

            # ----- height -----
            ref_h = ref(age_i, sex, "height")
            if height_ov > 0:
                height, h_src = height_ov, "entered by you"
            elif height_mode.startswith("From camera"):
                if pose is None:
                    height, h_src = ref_h, "reference (camera measurement failed: need full body, head and feet visible)"
                else:
                    cam_h = pose["pixel_h"] * distance * 100 / (focal_k * img.shape[0])
                    if 85 <= cam_h <= 200:
                        height, h_src = cam_h, "measured from camera"
                    else:
                        height, h_src = ref_h, f"reference (camera gave {cam_h:.0f} cm - unrealistic, check distance/calibration)"
            else:
                height, h_src = ref_h, "expected for this age & gender"

            # ----- weight -----
            med_bmi = ref(age_i, sex, "bmi50")
            hm = height / 100
            if weight_in > 0:
                weight, w_src, assessed = weight_in, "entered by you", True
            elif use_body and pose is not None and pose.get("fill"):
                bmi_est = med_bmi * float(np.clip(pose["fill"] / ref_fill, 0.6, 1.5))
                weight, w_src, assessed = bmi_est * hm ** 2, "estimated from body shape", True
            else:
                weight, w_src, assessed = med_bmi * hm ** 2, "expected for this age & height (average child)", False

            bmi = weight / hm ** 2
            info.update({"age": age_i, "sex": sex, "score": score, "height": height, "h_src": h_src,
                         "weight": weight, "w_src": w_src, "bmi": bmi, "assessed": assessed,
                         "status": classify(age_i, bmi, sex) if assessed else None,
                         "table_warn": not 5 <= age_i <= 18})
        st.session_state["res"] = (img, info)

if "res" in st.session_state:
    img_in, info = st.session_state["res"]
    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB), caption="Input")
    if info.get("drawn") is not None:
        c2.image(cv2.cvtColor(info["drawn"], cv2.COLOR_BGR2RGB), caption="MiVOLO result")

    if "error" in info:
        st.error(info["error"])
    else:
        if info["status"] is None:
            st.info("Nutrition status NOT assessed: weight is only the average for this age and height. "
                    "Enter the real weight in the sidebar, or use a full-body photo with body-shape estimation on.")
        elif info["status"] == "Normal":
            st.success(f"Status: {info['status']}")
        elif "Malnutrition" in info["status"]:
            st.error(f"Status: {info['status']}")
        else:
            st.warning(f"Status: {info['status']}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Gender", info["sex"])
        m2.metric("Age", f"{info['age']} yrs")
        m3.metric("Height", f"{info['height']:.0f} cm")
        m4.metric("Weight", f"{info['weight']:.1f} kg")
        m5.metric("BMI", f"{info['bmi']:.1f}")
        st.caption(f"Height: {info['h_src']}.  Weight: {info['w_src']}.")
        if info["table_warn"]:
            st.warning("Age is outside 5-18 years, so the WHO reference values were clamped to 5-18. "
                       "Results are not reliable for this age.")
        st.caption("Screening estimate only - not a clinical measurement. MiVOLO age is usually within a few years.")