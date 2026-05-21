# ============================================
# ELEPHANT DETECTION SYSTEM
# YOLO + CNN HYBRID PIPELINE
# STREAMLIT FULL UPDATED CODE
# ============================================

import streamlit as st
import cv2
import numpy as np
import os
import json
import hashlib
import pandas as pd

from PIL import Image
from datetime import datetime

from ultralytics import YOLO
from tensorflow.keras.models import load_model

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="🐘 Elephant Detection",
    layout="wide"
)

# ============================================
# USER AUTHENTICATION
# ============================================

USER_FILE = "users.json"

# CREATE USER FILE

if not os.path.exists(USER_FILE):

    with open(USER_FILE, "w") as f:

        json.dump({}, f)

# LOAD USERS

def load_users():

    with open(USER_FILE, "r") as f:

        return json.load(f)

# SAVE USERS

def save_users(users):

    with open(USER_FILE, "w") as f:

        json.dump(users, f)

# HASH PASSWORD

def hash_password(password):

    return hashlib.sha256(
        password.encode()
    ).hexdigest()

# SESSION STATE

if "logged_in" not in st.session_state:

    st.session_state.logged_in = False

# ============================================
# LOGIN / SIGNUP
# ============================================

if not st.session_state.logged_in:

    auth_option = st.sidebar.selectbox(
        "Authentication",
        ["Login", "Signup"]
    )

    users = load_users()

    # ========================================
    # SIGNUP
    # ========================================

    if auth_option == "Signup":

        st.title("📝 Signup")

        new_user = st.text_input(
            "Username"
        )

        new_pass = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Create Account"):

            if new_user in users:

                st.error(
                    "User already exists"
                )

            else:

                users[new_user] = hash_password(
                    new_pass
                )

                save_users(users)

                st.success(
                    "Account Created Successfully"
                )

    # ========================================
    # LOGIN
    # ========================================

    else:

        st.title("🔐 Login")

        username = st.text_input(
            "Username"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login"):

            hashed = hash_password(
                password
            )

            if (
                username in users
                and users[username] == hashed
            ):

                st.session_state.logged_in = True

                st.success(
                    "Login Successful"
                )

                st.rerun()

            else:

                st.error(
                    "Invalid Username or Password"
                )

    st.stop()

# ============================================
# LOAD YOLO MODEL
# ============================================

@st.cache_resource
def load_yolo_model():

    model = YOLO("best.pt")

    return model

# ============================================
# LOAD CNN MODEL
# ============================================

@st.cache_resource
def load_cnn_model():

    model = load_model(
        "final_elephant_cnn.h5"
    )

    return model

# ============================================
# LOAD MODELS
# ============================================

yolo_model = load_yolo_model()

cnn_model = load_cnn_model()

# ============================================
# THRESHOLDS
# ============================================

yolo_threshold = 0.3

cnn_threshold = 0.5

# ============================================
# TITLE
# ============================================

st.title("🐘 Elephant Detection System")

st.markdown("""
YOLO detects elephants  
CNN verifies whether detection is truly elephant
""")

# ============================================
# SIDEBAR
# ============================================

st.sidebar.header("Settings")

confidence_threshold = st.sidebar.slider(
    "YOLO Confidence",
    0.1,
    1.0,
    yolo_threshold,
    0.05
)

cnn_threshold = st.sidebar.slider(
    "CNN Threshold",
    0.1,
    1.0,
    cnn_threshold,
    0.05
)

# ============================================
# LOGOUT BUTTON
# ============================================

if st.sidebar.button("Logout"):

    st.session_state.logged_in = False

    st.rerun()

# ============================================
# TABS
# ============================================

tab1, tab2 = st.tabs([
    "📸 Image Detection",
    "🎥 Video Detection"
])

# ============================================
# IMAGE DETECTION
# ============================================

with tab1:

    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image:

        image = Image.open(uploaded_image)

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("🔍 Detect Elephants"):

            with st.spinner("Processing..."):

                # ====================================
                # CONVERT IMAGE
                # ====================================

                image_np = np.array(image)

                # RGB → BGR FIX
                image_np = cv2.cvtColor(
                    image_np,
                    cv2.COLOR_RGB2BGR
                )

                # CHECK IMAGE

                if image_np is None:

                    st.error("Image not found")

                    st.stop()

                # ====================================
                # RUN YOLO DETECTION
                # ====================================

                results = yolo_model(
                    image_np,
                    conf=confidence_threshold
                )

                result = results[0]

                # ====================================
                # DETECTION COUNT
                # ====================================

                final_count = 0

                confidences = []

                detection_data = []

                # ====================================
                # PROCESS EACH DETECTION
                # ====================================

                for i, box in enumerate(result.boxes):

                    # BOUNDING BOX

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    # YOLO CONFIDENCE

                    yolo_conf = float(
                        box.conf[0]
                    )

                    # CROP OBJECT

                    crop = image_np[
                        y1:y2,
                        x1:x2
                    ]

                    # SKIP EMPTY

                    if crop.size == 0:

                        continue

                    # =================================
                    # CNN PREPROCESSING
                    # =================================

                    crop_resized = cv2.resize(
                        crop,
                        (224, 224)
                    )

                    crop_resized = (
                        crop_resized / 255.0
                    )

                    crop_resized = np.expand_dims(
                        crop_resized,
                        axis=0
                    )

                    # =================================
                    # CNN PREDICTION
                    # =================================

                    prediction = cnn_model.predict(
                        crop_resized,
                        verbose=0
                    )

                    cnn_conf = float(
                        prediction[0][0]
                    )

                    elephant_conf = (
                        1 - cnn_conf
                    )

                    # =================================
                    # FINAL VERIFICATION
                    # =================================

                    if cnn_conf < cnn_threshold:

                        final_count += 1

                        confidences.append(
                            elephant_conf
                        )

                        # GREEN BOX

                        cv2.rectangle(
                            image_np,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        label = (
                            f"Elephant "
                            f"{elephant_conf:.2f}"
                        )

                        cv2.putText(
                            image_np,
                            label,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                        detection_data.append({

                            "ID": i + 1,

                            "YOLO Conf": round(
                                yolo_conf,
                                2
                            ),

                            "CNN Conf": round(
                                elephant_conf,
                                2
                            ),

                            "Status": "Accepted"
                        })

                    else:

                        # RED BOX

                        cv2.rectangle(
                            image_np,
                            (x1, y1),
                            (x2, y2),
                            (0, 0, 255),
                            2
                        )

                        cv2.putText(
                            image_np,
                            "Rejected",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                        detection_data.append({

                            "ID": i + 1,

                            "YOLO Conf": round(
                                yolo_conf,
                                2
                            ),

                            "CNN Conf": round(
                                elephant_conf,
                                2
                            ),

                            "Status": "Rejected"
                        })

                # ====================================
                # FINAL COUNT TEXT
                # ====================================

                cv2.putText(
                    image_np,
                    f"Total Elephants: {final_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    3
                )

                # ====================================
                # BGR → RGB FOR DISPLAY
                # ====================================

                output_rgb = cv2.cvtColor(
                    image_np,
                    cv2.COLOR_BGR2RGB
                )

                # ====================================
                # DISPLAY OUTPUT
                # ====================================

                st.image(
                    output_rgb,
                    caption="Detection Result",
                    use_container_width=True
                )

                # ====================================
                # STATS
                # ====================================

                avg_conf = (
                    np.mean(confidences)
                    if confidences
                    else 0
                )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "🐘 Total Elephants",
                        final_count
                    )

                with col2:

                    st.metric(
                        "🎯 Avg Confidence",
                        f"{avg_conf:.2f}"
                    )

                with col3:

                    st.metric(
                        "📦 YOLO Detections",
                        len(result.boxes)
                    )

                # ====================================
                # TABLE
                # ====================================

                if detection_data:

                    st.subheader(
                        "Detection Details"
                    )

                    df = pd.DataFrame(
                        detection_data
                    )

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                # ====================================
                # SAVE OUTPUT
                # ====================================

                output_folder = "outputs"

                os.makedirs(
                    output_folder,
                    exist_ok=True
                )

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                output_path = os.path.join(
                    output_folder,
                    f"output_{timestamp}.jpg"
                )

                cv2.imwrite(
                    output_path,
                    image_np
                )

                st.success(
                    f"Output Saved: {output_path}"
                )

# ============================================
# VIDEO DETECTION
# ============================================

with tab2:

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:

        temp_video = "temp_video.mp4"

        with open(temp_video, "wb") as f:

            f.write(
                uploaded_video.read()
            )

        if st.button(
            "🎬 Start Video Detection"
        ):

            cap = cv2.VideoCapture(
                temp_video
            )

            stframe = st.empty()

            max_elephants = 0

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:

                    break

                # YOLO DETECTION

                results = yolo_model(
                    frame,
                    conf=confidence_threshold
                )

                result = results[0]

                final_count = 0

                # PROCESS EACH DETECTION

                for box in result.boxes:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    crop = frame[
                        y1:y2,
                        x1:x2
                    ]

                    if crop.size == 0:

                        continue

                    crop_resized = cv2.resize(
                        crop,
                        (224, 224)
                    )

                    crop_resized = (
                        crop_resized / 255.0
                    )

                    crop_resized = np.expand_dims(
                        crop_resized,
                        axis=0
                    )

                    prediction = cnn_model.predict(
                        crop_resized,
                        verbose=0
                    )

                    cnn_conf = float(
                        prediction[0][0]
                    )

                    elephant_conf = (
                        1 - cnn_conf
                    )

                    if cnn_conf < cnn_threshold:

                        final_count += 1

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Elephant {elephant_conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )

                    else:

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 0, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            "Rejected",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2
                        )

                # UPDATE MAX

                if final_count > max_elephants:

                    max_elephants = final_count

                # DISPLAY COUNT

                cv2.putText(
                    frame,
                    f"Count: {final_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    3
                )

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                stframe.image(
                    frame_rgb,
                    channels="RGB",
                    use_container_width=True
                )

            cap.release()

            st.success(
                "Video Detection Completed"
            )

            st.metric(
                "Maximum Elephants Detected",
                max_elephants
            )

# ============================================
# FOOTER
# ============================================

st.markdown("---")

st.markdown(
    "🐘 YOLO + CNN Hybrid Elephant Detection System"
)