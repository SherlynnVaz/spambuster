import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(
    page_title="SpamBuster",
    page_icon="📨",
    layout="centered",
)

# ── Download NLTK data (runs once) ────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ── Load saved model & vectorizer ─────────────────────────────
@st.cache_resource  
# cache means it loads once and stays in memory
# instead of reloading every time you click the button
def load_model():
    with open('spam_model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        loaded_vectorizer = pickle.load(f)
    return loaded_model, loaded_vectorizer

model, vectorizer = load_model()

# ── Text cleaning (same function as training) ──────────────────
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) 
              for word in tokens 
              if word not in stop_words]
    return ' '.join(tokens)

# ── UI Layout ──────────────────────────────────────────────────
st.title("SpamBuster")
st.write("Check if your message is spam or ham.")

with st.expander("How it works", expanded=False):
    st.write(
        "This app cleans your text, transforms it with TF-IDF, and classifies it "
        "using your trained spam detection model."
    )

user_input = st.text_area(
    "Enter your message here:",
    placeholder="Example: Congratulations! You have won a free vacation. Reply now...",
    height=150,
)

if st.button("Check Message", type="primary"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        # Use the same preprocessing pipeline as model training.
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]

        if prediction == 1:
            confidence = float(probability[1])
            st.error("Spam detected")
            st.write("This message has strong spam-like patterns.")
            st.progress(confidence, text=f"Spam confidence: {confidence*100:.1f}%")
        else:
            confidence = float(probability[0])
            st.success("This looks like a legitimate message (Ham)")
            st.progress(confidence, text=f"Ham confidence: {confidence*100:.1f}%")