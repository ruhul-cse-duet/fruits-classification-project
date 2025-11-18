import streamlit as st
import time
import logging
logging.basicConfig(level=logging.INFO)
import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
from PIL import Image

from src.custom_resnet import prediction_img

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

 #y Sour 1', 'Cherry Wax Red 2', 'Cherry Wax Red 3', 'Cherry Wax not ripen 1', 'Cherry Wax not ripen 2', 'Cucumber 1', 'Cucumber 10', 'Cucumber 11', 'Cucumber 3', 'Cucumber 4', 'Cucumber 5', 'Cucumber 7', 'Cucumber 8', 'Cucumber 9', 'Gooseberry 1', 'Nectarine Flat 2', 'Nut 1', 'Nut 2', 'Nut 3', 'Nut 4', 'Nut 5', 'Onion 2', 'Onion Red 2', 'Onion White Peeled 1', 'Peach 3', 'Peach 4', 'Peach 5', 'Peach 6', 'Pear 1', 'Pear 10', 'Pear 11', 'Pear 12', 'Pear 13', 'Pear 3', 'Pear 5', 'Pear 6', 'Pear 7', 'Pear 8', 'Pear 9', 'Pistachio 1', 'Quince 2', 'Quince 3', 'Quince 4', 'Tomato 1', 'Tomato 10', 'Tomato 5', 'Tomato 7', 'Tomato 8', 'Tomato 9', 'Tomato Cherry Maroon 1', 'Tomato Cherry Orange 1', 'Tomato
class_labels = ['Apple 10', 'Apple 11', 'Apple 12', 'Apple 13', 'Apple 14', 'Apple 17', 'Apple 18', 'Apple 19', 'Apple 5', 'Apple 7', 'Apple 8', 'Apple 9', 'Apple Core 1', 'Apple Red Yellow 2', 'Apple worm 1', 'Avocado Black 1', 'Avocado Black 2', 'Avocado Green 1', 'Banana 3', 'Banana 4', 'Beans 1', 'Blackberrie 1', 'Blackberrie 2', 'Blackberrie half rippen 1', 'Blackberrie not rippen 1', 'Cabbage red 1', 'Cactus fruit green 1', 'Cactus fruit red 1', 'Caju seed 1', 'Cherimoya 1', 'Cherry 3', 'Cherry 4', 'Cherry 5', 'Cherry Rainier 2', 'Cherry Rainier 3', 'Cherry Sour 1', 'Cherry Wax Red 2', 'Cherry Wax Red 3', 'Cherry Wax not ripen 1', 'Cherry Wax not ripen 2', 'Cucumber 1', 'Cucumber 10', 'Cucumber 11', 'Cucumber 3', 'Cucumber 4', 'Cucumber 5', 'Cucumber 7', 'Cucumber 8', 'Cucumber 9', 'Gooseberry 1', 'Nectarine Flat 2', 'Nut 1', 'Nut 2', 'Nut 3', 'Nut 4', 'Nut 5', 'Onion 2', 'Onion Red 2', 'Onion White Peeled 1', 'Peach 3', 'Peach 4', 'Peach 5', 'Peach 6', 'Pear 1', 'Pear 10', 'Pear 11', 'Pear 12', 'Pear 13', 'Pear 3', 'Pear 5', 'Pear 6', 'Pear 7', 'Pear 8', 'Pear 9', 'Pistachio 1', 'Quince 2', 'Quince 3', 'Quince 4', 'Tomato 1', 'Tomato 10', 'Tomato 5', 'Tomato 7', 'Tomato 8', 'Tomato 9', 'Tomato Cherry Maroon 1', 'Tomato Cherry Orange 1', 'Tomato Cherry Red 2', 'Tomato Cherry Yellow 1', 'Tomato Maroon 2', 'apple_6', 'apple_braeburn_1', 'apple_crimson_snow_1', 'apple_golden_1', 'apple_golden_2', 'apple_golden_3', 'apple_granny_smith_1', 'apple_hit_1', 'apple_pink_lady_1', 'apple_red_1', 'apple_red_2', 'apple_red_3', 'apple_red_delicios_1', 'apple_red_yellow_1', 'apple_rotten_1', 'cabbage_white_1', 'carrot_1', 'eggplant_long_1', 'zucchini_1', 'zucchini_dark_1']

st.set_page_config(page_title="Fruits Classification System", layout="wide")
with open("assets/style.css", "r", encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
if 'page' not in st.session_state:
    st.session_state['page'] = 'home'
if 'uploader_key' not in st.session_state:
    st.session_state['uploader_key'] = 0
if 'pred_label' not in st.session_state:
    st.session_state['pred_label'] = None
app_mode = st.session_state['page']



if(app_mode == "home"):
    st.markdown('<h1 class="title"; style="text-align:center; margin: 0.5rem 0;">Fruits Classification System</h1>', unsafe_allow_html=True)
    st.markdown('<style>[data-testid="stSidebar"]{display:none;}</style>', unsafe_allow_html=True)
    colA, colB = st.columns([1.2, 1])
    with colA:
        st.markdown(
            """
            <div class="hero">
              <div>
                <p class="hero-t">Our app classifies fruit images into multiple categories 🍎🥑🍒
                    It uses a deep learning ResNet model trained on fruit datasets for accurate predictions.
                    Upload a fruit image and instantly see the predicted class with confidence.
                    The app provides a modern, interactive interface built with Streamlit for easy use by students, researchers, and hobbyists.
                    This tool is for education and demo purposes.
                </p>
                <div class="cta"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("What do we classify?", expanded=True):
            st.markdown(
                "- **Coverage**: 109 fruit classes including apples, avocados, cherries, tomatoes, cucumbers, pears, peaches, nuts, onions, and more.\n"
                "- **How it works**: Upload any single-fruit photo and the ResNet model predicts the closest label with confidence scores.\n"
                
            )

        start = st.button("Start Analysis", type="primary")
        if start:
            st.session_state['page'] = 'analysis'
            # reset uploader by bumping key and clear prediction
            st.session_state['uploader_key'] += 1
            st.session_state['pred_label'] = None
            st.rerun()
        st.markdown(
            """
            <div class="card-grid">
                <div class="card"><h3>On CPU/GPU</h3><p>
                    Custom ResNet CNN (2-class), trained on 5,000 images, 99.8% accuracy.<br/>
                    Runs on CPU by default; accelerates with CUDA if available.</p>
                </div>
              <div class="card"><h3>Fast Results</h3><p>Get instant predictions with confidence scores.</p></div>
            </div>
            """,
             unsafe_allow_html=True,
        )
    with colB:
        import os
        sample_image_path = "test_img/apple red yellow.jpg"
        if os.path.exists(sample_image_path):
            st.image(sample_image_path, caption="Example Fruit Image", width='stretch')
        else:
            st.info("Sample image not found. Please upload an image to test the application.")
        
    st.markdown(
        """
            <div class="footer">Developed by Ruhul Amin. <a href="mailto:ruhul.cse.duet@gmail.com">Contact By Email</a></div>
        """, unsafe_allow_html=True,
    )
elif(app_mode=="analysis"):
    # Top navigation
    nav_cols = st.columns([0.2, 0.6, 0.2])
    with nav_cols[0]:
        if st.button("Home"):
            st.session_state['page'] = 'home'
            st.session_state['uploader_key'] += 1
            st.session_state['pred_label'] = None
            st.rerun()
    with nav_cols[1]:
        st.markdown('<div id="stroke-analysis"></div>', unsafe_allow_html=True)
    with nav_cols[2]:
        pass

    st.markdown('<div id="cancer-analysis"><p>Fruits Classification</p></div>', unsafe_allow_html=True)
    #st.header("Brain Cancer Analysis")
    uploaded = st.file_uploader(
        "Upload Fruit Image",
        type=["jpg", "jpeg", "png"],
        key=f"uploader_{st.session_state['uploader_key']}"
    )

    if uploaded is None:
        st.info("Please upload a histopathology image to proceed.")
    else:
        image = Image.open(uploaded).convert('RGB')
        display_image = image.resize((400,400))
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(display_image, caption="Uploaded Image", width=400)
            c1, c2 = st.columns(2)
            with c1:
                predict_clicked = st.button("Predict", type="primary")
            with c2:
                clear_clicked = st.button("Clear")

        if clear_clicked:
            st.session_state['uploader_key'] += 1
            st.session_state['pred_label'] = None
            st.rerun()

        if predict_clicked:
            # Classification preprocessing (no torchvision)
            image_resized = image.resize((256,256))
            img_array = np.array(image_resized).astype(np.float32) / 255.0
            if img_array.ndim == 2:
                img_array = np.stack([img_array]*3, axis=-1)
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_tensor = (img_tensor - mean) / std

            def to_device(data, device):
                if isinstance(data, (list,tuple)):
                    return [to_device(x, device) for x in data]
                return data.to(device, non_blocking=True)

            x = img_tensor.unsqueeze(0)
            x = to_device(x, device)

            with st.spinner("Running prediction..."):
                start = time.time()
                Pred_indx = prediction_img(x)

                pred_label = class_labels[Pred_indx[0].item()]
                st.session_state['pred_label'] = pred_label
                end = time.time()
                logging.info(f"Prediction Response Time: {end - start:.4f} sec")

            with col2:
                if st.session_state['pred_label']:
                    st.image(display_image, caption=f"Prediction: {st.session_state['pred_label']}", width=400)
                else:
                    st.image(display_image, caption="Prediction: -", width=400)

            
    st.markdown(
        """
             <div class="footer">Developed by Ruhul Amin. <a href="mailto:ruhul.cse.duet@gmail.com">Contact By Email</a></div>
        """, unsafe_allow_html=True,
    )

# streamlit run App.py