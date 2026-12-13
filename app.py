
import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Low-Light Image Enhancement",
    layout="wide"
)

st.title("Low-Light Image Enhancement System")

st.write(
    "An OpenCV-Based Low-Light Image Enhancement "
    "and Quality Assessment System"
)

uploaded_file = st.file_uploader(
    "Upload a Low-Light Image",
    type=["jpg", "jpeg", "png"]
)

method = st.selectbox(
    "Select Enhancement Method",
    [
        "Histogram Equalization",
        "CLAHE",
        "Gamma Correction"
    ]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    enhanced = None

    if method == "Histogram Equalization":

        # Reduce noise
        denoised = cv2.fastNlMeansDenoisingColored(
            img, None, 5, 5, 7, 21
        )

        # Convert to LAB
        lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)

        l, a, b = cv2.split(lab)

        # Apply Histogram Equalization
        l_eq = cv2.equalizeHist(l)

        # Merge channels
        result = cv2.merge((l_eq, a, b))

        enhanced = cv2.cvtColor(
            result, cv2.COLOR_LAB2RGB
        )

    elif method == "CLAHE":

        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        l_clahe = clahe.apply(l)

        result = cv2.merge((l_clahe, a, b))

        enhanced = cv2.cvtColor(
            result, cv2.COLOR_LAB2RGB
        )

    elif method == "Gamma Correction":

        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        normalized = l / 255.0
        corrected = np.power(normalized, 0.6)

        corrected = np.uint8(corrected * 255)

        result = cv2.merge((corrected, a, b))

        enhanced = cv2.cvtColor(
            result, cv2.COLOR_LAB2RGB
        )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(img, use_container_width=True)

    with col2:
        st.subheader("Enhanced Image")
        st.image(enhanced, use_container_width=True)

    st.success("Image Enhancement Completed!")
