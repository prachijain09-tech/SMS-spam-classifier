import streamlit as st
import pickle
import string
import nltk

nltk.download('punkt_tab') 

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# NLTK Resources
nltk.download('punkt')
nltk.download('stopwords')

ps = PorterStemmer()

# Aapka Data Preprocessing Function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]
    y = [ps.stem(i) for i in y]
    return " ".join(y)

# 1. Model aur Vectorizer Load karein
tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

# 2. UI Layout
st.set_page_config(page_title="SMS Spam Classifier", page_icon="✉️")
st.title("📧 Email/SMS Spam Classifier")
st.write("This Model is Completely based on Machine Learning Concepts.")
# placeholder : kuch na likha ho tbb ye dikhega 

input_sms = st.text_area("Copy Your Message here", placeholder="Type here...")

if st.button('Check Prediction'):
    if input_sms:
        # 1. Preprocess
        transformed_sms = transform_text(input_sms)
        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms])
        # 3. Predict
        result = model.predict(vector_input)[0]
        # 4. Display
        if result == 1:
            st.error("Don't get Trapped It can be SPAM!!")
        else:
            st.success("Don't Worry it's  NORMAL (Ham) message.")
    else:
        st.warning("Pehle kuch text toh likhiye!")