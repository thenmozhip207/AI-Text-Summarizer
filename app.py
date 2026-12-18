
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main-title {
    text-align: center;
    color: #4A90E2;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: gray;
    font-size: 17px;
}
.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL CONFIGURATION ----------------

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision="refs/pr/29"
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        revision="refs/pr/29",
        use_safetensors=True
    )

    model.eval()

    return tokenizer, model


# ---------------- SUMMARIZATION FUNCTION ----------------

def summarize_text(text, summary_length):

    tokenizer, model = load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    settings = {
        "Short": (30, 60),
        "Medium": (60, 120),
        "Long": (100, 180)
    }

    min_len, max_len = settings[summary_length]

    with torch.inference_mode():

        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_len,
            min_length=min_len,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# ---------------- APPLICATION HEADER ----------------

st.markdown(
    '<p class="main-title">📝 AI Text Summarizer</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Transform lengthy text into clear and concise summaries using AI</p>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- USER INPUT ----------------

st.header("Enter Your Text")

user_text = st.text_area(
    "Paste your article or paragraph below:",
    height=220,
    placeholder="Enter your text here..."
)

col1, col2 = st.columns(2)

with col1:

    summary_length = st.selectbox(
        "Choose Summary Length",
        ["Short", "Medium", "Long"]
    )

with col2:

    st.info("🤖 AI-powered automatic summarization")

# ---------------- GENERATE SUMMARY ----------------

if st.button("✨ Generate AI Summary"):

    if not user_text.strip():

        st.warning("Please enter some text first.")

    elif len(user_text.split()) < 30:

        st.warning("Please enter at least 30 words.")

    else:

        try:

            with st.spinner("AI is generating your summary..."):

                summary = summarize_text(
                    user_text,
                    summary_length
                )

            st.success("Summary generated successfully!")

            st.divider()

            # SUMMARY OUTPUT

            st.header("📄 Generated Summary")

            st.write(summary)

            # WORD COUNT

            original_words = len(user_text.split())
            summary_words = len(summary.split())

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Original Words",
                    original_words
                )

            with col2:
                st.metric(
                    "Summary Words",
                    summary_words
                )

            with col3:

                reduction = (
                    (original_words - summary_words)
                    / original_words
                ) * 100

                st.metric(
                    "Text Reduction",
                    f"{reduction:.1f}%"
                )

            # DOWNLOAD SUMMARY

            st.download_button(
                label="⬇️ Download Summary",
                data=summary,
                file_name="AI_Summary.txt",
                mime="text/plain"
            )

        except Exception as e:

            st.error(
                "Unable to generate summary. Please check "
                "your model installation and internet connection."
            )

            st.exception(e)


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>AI Text Summarizer | Developed using Python, "
    "Streamlit and Hugging Face Transformers</center>",
    unsafe_allow_html=True
)
