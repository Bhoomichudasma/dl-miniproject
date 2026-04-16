import time

import pandas as pd
import streamlit as st

from src.compare_models import build_comparison_table
from src.config import CHECKPOINTS_DIR, DEFAULT_TOPIC, OUTPUTS_DIR, TOPICS
from src.diffusion_generate import generate_diffusion_image
from src.sample_gan import generate_gan_image, get_gan_checkpoint_path, latest_gan_training_seconds


st.set_page_config(
    page_title="Educational Image Generation",
    page_icon="🧠",
    layout="wide",
)


def ensure_output_dirs() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "Not available"
    return f"{seconds:.2f} sec"


def main() -> None:
    ensure_output_dirs()

    st.title("Educational Image Generation using GAN and Diffusion Models")
    st.write("Generate a topic-based educational image with a trained GAN and a pretrained diffusion model, then compare them.")

    topics = TOPICS
    selected_topic = st.selectbox("Choose a topic", topics, index=topics.index(DEFAULT_TOPIC))
    st.caption(f"GAN checkpoint expected at: {get_gan_checkpoint_path(selected_topic)}")

    if st.button("Generate"):
        gan_checkpoint = get_gan_checkpoint_path(selected_topic)
        gan_output = OUTPUTS_DIR / f"gan_{selected_topic}.png"
        diffusion_output = OUTPUTS_DIR / f"diffusion_{selected_topic}.png"
        gan_training_seconds = latest_gan_training_seconds(selected_topic)

        col1, col2 = st.columns(2)

        with st.spinner("Generating GAN image..."):
            if gan_checkpoint.exists():
                gan_start = time.perf_counter()
                gan_image = generate_gan_image(selected_topic, gan_checkpoint, gan_output)
                gan_time = time.perf_counter() - gan_start
            else:
                gan_image = None
                gan_time = None

        with st.spinner("Generating diffusion image..."):
            diffusion_start = time.perf_counter()
            diffusion_image = generate_diffusion_image(selected_topic, diffusion_output)
            diffusion_time = time.perf_counter() - diffusion_start

        with col1:
            st.subheader("GAN Output")
            if gan_image is not None:
                st.image(str(gan_image), use_container_width=True)
                st.write(f"Generation time: {format_seconds(gan_time)}")
            else:
                st.warning("No GAN checkpoint found. Train the model first using src/train_gan.py.")

        with col2:
            st.subheader("Diffusion Output")
            st.image(str(diffusion_image), use_container_width=True)
            st.write(f"Generation time: {format_seconds(diffusion_time)}")

        comparison = build_comparison_table(
            gan_generation_time=gan_time,
            diffusion_generation_time=diffusion_time,
            gan_checkpoint_exists=gan_checkpoint.exists(),
            gan_training_time=gan_training_seconds,
        )

        st.subheader("Comparison Table")
        st.table(comparison)

        chart_df = pd.DataFrame(
            {
                "Model": ["GAN", "Diffusion"],
                "Time (seconds)": [gan_time or 0.0, diffusion_time],
            }
        ).set_index("Model")
        st.subheader("Generation Time Chart")
        st.bar_chart(chart_df)


if __name__ == "__main__":
    main()
