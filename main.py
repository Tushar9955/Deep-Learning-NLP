
import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# Load the IMDB dataset word index
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

#Load pre-trained model with ReLU activation
model = load_model('/content/drive/MyDrive/Deep Learning NLP/SimpleRNN/simple_rnn_imdb.h5')

#2. Helper Functions
#Function to decode reviews
def decode_review(encoded_review):
  return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

#Function to preprocess user input
def preprocess_text(text):
  words = re.findall(r'[a-z0-9]+', text.lower())
  encoded_review = []
  for word in words:
    i = word_index.get(word)
    if i is not None and (i + 3) < 10000:
      encoded_review.append(i + 3)
    else:
      encoded_review.append(2)
  padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
  return padded_review

# Streamlit app
st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative.')

# User input
user_input = st.text_area('Movie Review')

if st.button('Classify'):

  preprocessed_input = preprocess_text(user_input)

  # Make Prediction
  prediction = model.predict(preprocessed_input)
  sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

  # Display Results
  st.write(f'Sentiment: {sentiment}')
  st.write(f'Prediction score: {prediction[0][0]}')
else:
  st.write('Please enter a movie review.')
