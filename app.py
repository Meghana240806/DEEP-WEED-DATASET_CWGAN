import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
from PIL import Image
import time

# --- Configuration ---
IMG_SIZE = 64
NUM_CLASSES = 9
LATENT_DIM = 128

WEED_CLASSES = {
    0: "Chinee Apple", 1: "Lantana", 2: "Parkinsonia", 3: "Parthenium",
    4: "Prickly Acacia", 5: "Rubber Vine", 6: "Siam Weed", 7: "Snake Weed",
    8: "Negative (Background/No Weed)"
}

# --- 1. Page Config & Custom CSS ---
st.set_page_config(page_title="DeepWeeds AI Vision", page_icon="🌿", layout="wide")

# Injecting Custom CSS for a premium look
st.markdown("""
<style>
    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom Headers */
    h1 {color: #2e7b32; font-weight: 800;}
    h2 {color: #3e8e41; font-weight: 600;}
    
    /* Premium Button Styling */
    .stButton>button {
        background-color: #2e7b32; color: white; border-radius: 8px;
        font-weight: bold; border: none; transition: 0.3s; width: 100%;
    }
    .stButton>button:hover {
        background-color: #1b5e20; color: white; box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- 2. Professional Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/1892/1892751.png", width=80)
    st.title("Project Overview")
    st.markdown("""
    **DeepWeeds AI Vision** is an advanced dual-model framework designed for agricultural tech.
    
    **Engineered Models:**
    * **🎨 CWGAN-GP:** Generates synthetic, high-fidelity training data for rare invasive species.
    * **🔍 CNN Classifier:** A deep learning vision model trained to identify real-world weeds.
    """)
    st.divider()
    st.info("💡 **Teacher's Note:** This application demonstrates both Generative and Discriminative AI running locally.")

# --- 3. Main Header ---
st.title("🌿 DeepWeeds AI Vision Hub")
st.markdown("##### Advanced Synthesis and Classification of Invasive Plant Species")
st.divider()

# --- 4. Load AI Models ---
@st.cache_resource(show_spinner=False)
def load_generator():
    label_input = layers.Input(shape=(1,), name='label_input')
    label_embedding = layers.Flatten()(layers.Embedding(input_dim=NUM_CLASSES, output_dim=50)(label_input)) 
    noise_input = layers.Input(shape=(LATENT_DIM,), name='noise_input')
    merged_input = layers.Concatenate()([noise_input, label_embedding])

    x = layers.Dense(4 * 4 * 256, use_bias=False)(merged_input)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = layers.Reshape((4, 4, 256))(x)

    for filters in [128, 64, 32]:
        x = layers.Conv2DTranspose(filters, kernel_size=4, strides=2, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(alpha=0.2)(x)

    output_image = layers.Activation('tanh', dtype='float32')(layers.Conv2DTranspose(3, kernel_size=4, strides=2, padding='same')(x))
    model = tf.keras.Model(inputs=[noise_input, label_input], outputs=output_image)
    model.load_weights('generator_weights_epoch_20.weights.h5')
    return model

@st.cache_resource(show_spinner=False)
def load_classifier():
    return tf.keras.models.load_model('weed_classifier.keras')

with st.spinner("Initializing Neural Networks..."):
    generator = load_generator()
    classifier = load_classifier()

# --- 5. Clean Tab Layout ---
tab1, tab2 = st.tabs(["🎨 The Synthesizer (GAN)", "🔍 The Detector (CNN)"])

# ==========================================
# TAB 1: THE GENERATOR
# ==========================================
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("Data Generation Engine")
        st.write("Command the Conditional Wasserstein GAN to imagine new variations of specific invasive species.")
        selected_class_name = st.selectbox("🎯 Target Species to Generate:", list(WEED_CLASSES.values()))
        selected_label = list(WEED_CLASSES.keys())[list(WEED_CLASSES.values()).index(selected_class_name)]
        
        st.markdown("<br>", unsafe_allow_html=True)
        generate_btn = st.button("🚀 Synthesize Image")

    with col2:
        if generate_btn:
            with st.spinner("Synthesizing pixel data..."):
                time.sleep(0.5) # Slight pause for dramatic effect
                random_noise = tf.random.normal(shape=(1, LATENT_DIM))
                condition_label = tf.constant([[selected_label]])
                
                generated_img = generator([random_noise, condition_label], training=False)
                generated_img = (generated_img[0] * 127.5) + 127.5
                img_pil = Image.fromarray(tf.cast(generated_img, tf.uint8).numpy())
                
                st.image(img_pil, caption=f"AI Generated: {selected_class_name}", use_column_width=True)
                st.success("Synthesis Complete!")

# ==========================================
# TAB 2: THE CLASSIFIER
# ==========================================
with tab2:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("Field Image Analysis")
        st.write("Upload a field sample, and the Convolutional Neural Network will extract features to identify the species.")
        uploaded_file = st.file_uploader("📂 Upload Plant Image (JPG/PNG)", type=["jpg", "png", "jpeg"])
        
        if uploaded_file is not None:
            user_image = Image.open(uploaded_file).convert('RGB')
            st.image(user_image, caption="Field Sample", width=300)
            analyze_btn = st.button("🔬 Analyze Sample")

    with col2:
        if uploaded_file is not None and analyze_btn:
            # Fake progress bar for a "thinking" effect
            progress_text = "Extracting visual features..."
            my_bar = st.progress(0, text=progress_text)
            for percent_complete in range(100):
                time.sleep(0.01)
                my_bar.progress(percent_complete + 1, text=progress_text)
            my_bar.empty()

            # Real Model Prediction
            img_resized = user_image.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.array(img_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            predictions = classifier.predict(img_array)
            predicted_label = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            # Display results with Streamlit Metrics
            st.subheader("Analysis Results:")
            st.metric(label="Detected Species", value=WEED_CLASSES[predicted_label])
            st.metric(label="Network Confidence", value=f"{confidence:.2f}%")
            
            if confidence > 80:
                st.balloons() # Fun animation for high confidence!
                st.success("High confidence identification achieved.")
            else:
                st.warning("Low confidence. Consider providing a clearer image.")