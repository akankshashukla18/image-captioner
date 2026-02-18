# =============================================================================
# PROJECT 3: Multimodal Image Analyzer
# Workshop: Building with the Free Gemini API
# =============================================================================
# WHAT THIS PROJECT TEACHES:
#   1. How to send BOTH images and text to Gemini (Multimodal inputs)
#   2. How to load images using the Pillow (PIL) library
#   3. How prompt engineering changes the AI's output on the same image
#   4. Building a clean two-column Streamlit UI
#
# HOW TO RUN:
#   1. pip install -r requirements.txt
#   2. streamlit run image_captioner.py
# =============================================================================

import streamlit as st
import google.generativeai as genai
from PIL import Image  # Pillow — for opening and handling image files


# =============================================================================
# SECTION 1: CONFIGURATION
# =============================================================================

MODEL_NAME = "gemini-2.5-flash"

# --- Analysis Modes ---
# Each key = friendly name shown to user
# Each value = the instruction injected into the prompt
# SAME image + DIFFERENT instruction = COMPLETELY different output
# This is prompt engineering in action — great to demo live!
ANALYSIS_MODES = {
    "📝 Detailed Description": (
        "Describe this image in rich, vivid detail. Cover the main subjects, "
        "background, colors, mood, and any interesting elements you notice."
    ),
    "🔍 Critical Analysis": (
        "Analyze this image critically. Discuss the composition, lighting, "
        "framing, and what story or message it might be conveying."
    ),
    "😂 Funny Caption": (
        "You are a witty comedian. Write 3 different short, funny captions "
        "for this image. Make them clever and humorous."
    ),
    "♿ Alt Text Generator": (
        "Generate a concise, descriptive alt text for this image suitable for "
        "visually impaired users. Be accurate and informative in 1-2 sentences."
    ),
    "❓ Custom Question": (
        # Placeholder — replaced by the user's own question at runtime
        "CUSTOM"
    ),
}


# =============================================================================
# SECTION 2: GEMINI SETUP
# =============================================================================

@st.cache_resource
def load_model(api_key: str):
    """
    Configures the Gemini API and returns a GenerativeModel instance.

    @st.cache_resource ensures this only runs ONCE per session,
    not on every button click — keeps the app fast and efficient.

    Args:
        api_key: The user's Gemini API key.

    Returns:
        A configured GenerativeModel ready to receive image + text inputs.
    """
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name=MODEL_NAME)
    return model


# =============================================================================
# SECTION 3: CORE MULTIMODAL FUNCTION
# =============================================================================

def analyze_image(model, image: Image.Image, prompt: str) -> str:
    """
    Sends an image AND a text prompt to Gemini and returns the response.

    THIS IS THE KEY TEACHING MOMENT of this project.
    Notice we pass a LIST containing both a string and an image object.
    Gemini reads both simultaneously — that's what "multimodal" means.

    Args:
        model:  The loaded GenerativeModel instance.
        image:  A PIL Image object (the uploaded image).
        prompt: The instruction telling Gemini what to do with the image.

    Returns:
        The AI's response as a plain string.
    """
    # THE MAGIC LINE — a list with [text, image] sent together
    response = model.generate_content([prompt, image])
    return response.text


def build_prompt(selected_mode: str, custom_question: str):
    """
    Constructs the final prompt based on the user's chosen analysis mode.

    Handles the special case of 'Custom Question' where we swap the
    placeholder with whatever the user actually typed.

    Args:
        selected_mode:   The mode chosen from the dropdown.
        custom_question: The user's typed question (may be empty).

    Returns:
        A ready-to-use prompt string, or None if custom question is empty.
    """
    instruction = ANALYSIS_MODES[selected_mode]

    if instruction == "CUSTOM":
        if not custom_question.strip():
            return None  # Signal that the user forgot to type a question
        return custom_question

    return instruction


# =============================================================================
# SECTION 4: STREAMLIT UI
# =============================================================================

def main():
    """Main function — renders the full Streamlit application."""

    st.set_page_config(
        page_title="Image Analyzer",
        page_icon="🖼️",
        layout="wide",
    )

    st.title("🖼️ Multimodal Image Analyzer")
    st.caption("Powered by Gemini Vision | Workshop Project 3")
    st.markdown(
        "Upload any image and let Gemini analyze it in multiple ways. "
        "This project demonstrates **multimodal AI** — sending both text "
        "and images to the model at the same time."
    )
    st.divider()

    # -------------------------------------------------------------------------
    # SIDEBAR
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Key — student pastes their own key here
        api_key = st.text_input(
            label="Gemini API Key",
            type="password",
            placeholder="Paste your key here...",
            help="Get your free key from: aistudio.google.com",
        )

        st.divider()

        st.subheader("🎨 Analysis Mode")
        selected_mode = st.selectbox(
            label="Choose what Gemini should do:",
            options=list(ANALYSIS_MODES.keys()),
        )

        # Only show the custom question box when that mode is selected
        custom_question = ""
        if selected_mode == "❓ Custom Question":
            custom_question = st.text_area(
                label="Your Question",
                placeholder="e.g., What breed is the dog in this image?",
                height=100,
            )

        st.divider()
        st.info(
            "💡 **Teaching Note:**\n\n"
            "Try all 4 modes on the same image. Same image, different "
            "prompt = completely different output. That's prompt engineering!"
        )

    # -------------------------------------------------------------------------
    # MAIN AREA
    # -------------------------------------------------------------------------

    uploaded_file = st.file_uploader(
        label="Upload an Image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported: JPG, PNG, WEBP",
    )

    if uploaded_file is not None:

        # Open as PIL Image — required because Gemini SDK accepts PIL objects
        image = Image.open(uploaded_file)

        # Two-column layout: image on left, results on right
        col_image, col_results = st.columns([1, 1], gap="large")

        with col_image:
            st.subheader("🖼️ Your Image")
            st.image(image, use_container_width=True)
            st.caption(
                f"**File:** {uploaded_file.name} | "
                f"**Size:** {image.width}×{image.height}px"
            )

        with col_results:
            st.subheader("🤖 AI Analysis")

            analyze_button = st.button(
                label=f"✨ Analyze — {selected_mode}",
                type="primary",
                use_container_width=True,
            )

            if analyze_button:

                if not api_key:
                    st.error("🔑 Please enter your Gemini API Key in the sidebar.")

                else:
                    prompt = build_prompt(selected_mode, custom_question)

                    if prompt is None:
                        st.warning("✍️ Please type your question in the sidebar first.")

                    else:
                        try:
                            model = load_model(api_key)

                            with st.spinner("Gemini is analyzing your image... 🔍"):
                                result = analyze_image(model, image, prompt)

                            st.success("✅ Analysis complete!")
                            st.divider()
                            st.markdown(result)

                        except Exception as e:
                            st.error(f"❌ Error: {e}")
                            st.info(
                                "Common causes: Invalid API key, or rate limit hit. "
                                "Wait a moment and try again."
                            )

    else:
        st.info("👆 Upload an image above to get started!")

        st.markdown("### 💡 Things to try:")
        st.markdown(
            "- Upload a **photo of your notes** → ask Gemini to summarize them\n"
            "- Upload a **chart or graph** → ask for an explanation\n"
            "- Upload **any photo** → try all 4 analysis modes and compare results"
        )


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()