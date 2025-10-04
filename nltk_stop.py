import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

text=" The data set given satisfies the requirement for model generation.This is used in Data Science Lab"

stop_word=set(stopwords.words('english'))
tokens=word_tokenize(text.lower())

filtered=[word for word in tokens if word not in stop_word]

print("Filtered Words:",filtered)