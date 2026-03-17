import streamlit as st
from groq import Groq
import os

# Page configuration for a professional look
st.set_page_config(
    page_title="Para Detect | Semantic Analysis",
    page_icon="🔍",
    layout="centered"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stTextArea textarea {
        border-radius: 10px;
    }
    .stButton button {
        width: 100%;
        border-radius: 20px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

def analyze_paraphrase(text1, text2, client, model):
    """Sends a structured prompt to Groq to analyze text similarity."""
    system_prompt = "You are an expert linguistic analyst specializing in semantic similarity and paraphrase detection."
    
    user_prompt = f"""
    Analyze the following two texts and determine if Text B is a paraphrase of Text A.
    
    Text A: "{text1}"
    Text B: "{text2}"
    
    Provide your response in the following structured format:
    1. Result: [PARAPHRASE / NOT A PARAPHRASE / PARTIAL PARAPHRASE]
    2. Similarity Score: [0-100]%
    3. Reasoning: [A brief explanation of why they are or are not paraphrases, noting changes in tone, active/passive voice, or meaning.]
    """

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model=model,
            temperature=0.2, # Low temperature for factual consistency
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# --- UI LAYOUT ---
st.title("🔍 Para Detect")
st.markdown("Detect if two sentences or paragraphs carry the same meaning using **Groq LPUs**.")

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Groq API Key:", type="password", help="Get your key at console.groq.com")
    model_choice = st.selectbox(
        "Select Model",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        index=0
    )
    st.info("The 70B model is more accurate for complex nuances, while the 8B model is faster.")

# Input Area
col1, col2 = st.columns(2)
with col1:
    text_a = st.text_area("Original Text (A)", placeholder="Paste original content here...", height=150)
with col2:
    text_b = st.text_area("Comparison Text (B)", placeholder="Paste text to check here...", height=150)

# Execution
if st.button("Run Paraphrase Detection"):
    if not api_key:
        st.error("Please provide a Groq API Key in the sidebar to continue.")
    elif not text_a.strip() or not text_b.strip():
        st.warning("Please fill in both text fields.")
    else:
        with st.spinner("Analyzing semantics..."):
            client = Groq(api_key=api_key)
            analysis = analyze_paraphrase(text_a, text_b, client, model_choice)
            
            st.subheader("📊 Analysis Results")
            st.markdown("---")
            st.write(analysis)
            
            # Additional utility: Word count comparison
            wc_a = len(text_a.split())
            wc_b = len(text_b.split())
            st.caption(f"Word Count - Text A: {wc_a} | Text B: {wc_b}")

st.divider()
st.caption("Powered by Streamlit & Groq Cloud")