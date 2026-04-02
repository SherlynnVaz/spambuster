# SpamBuster — SMS Spam Classifier

A machine learning web app that classifies text messages as Spam or Ham using Natural Language Processing.

## 🧠 How It Works
1. Text is cleaned — lowercased, punctuation removed, stop words filtered
2. Lemmatization reduces words to their root form
3. TF-IDF converts text into numerical features
4. Multinomial Naive Bayes model classifies the message
5. Result displayed with confidence score

## 📊 Model Performance
| Metric | Ham | Spam |
|--------|-----|------|
| Precision | 98% | 93% |
| Recall | 99% | 90% |
| F1 Score | 99% | 92% |

## 🛠️ Tech Stack
- Python
- Scikit-learn (Naive Bayes, TF-IDF)
- NLTK (text preprocessing)
- Streamlit (web app)
- Pandas & NumPy

## ⚙️ Run Locally

1. Clone the repo
   git clone https://github.com/YOUR_USERNAME/spambuster.git
   cd spambuster

2. Create virtual environment
   python3 -m venv SPAM_ENV
   source SPAM_ENV/bin/activate

3. Install dependencies
   pip install -r requirements.txt

4. Run the app
   streamlit run app.py

## 📁 Project Structure
spambuster/
├── app.py                  # Streamlit web app
├── spam_eda.ipynb          # Full ML pipeline notebook
├── spam_model.pkl          # Trained model
├── tfidf_vectorizer.pkl    # Saved vectorizer
├── spam.csv                # Dataset
├── requirements.txt        # Dependencies
└── README.md               # This file