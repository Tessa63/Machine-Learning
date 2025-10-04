
from nltk import word_tokenize, sent_tokenize
text=" The data set given satisfies the requirement for model generation. This is used in Data Science Lab"
wt=word_tokenize(text)
st=sent_tokenize(text)
print("Work tokenized:",wt)
print("Sentence tokenized:",st)