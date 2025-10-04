from nltk import pos_tag, word_tokenize
text=" The data set given satisfies the requirement for model generation.This is used in Data Science Lab"
tokenized_text=word_tokenize(text)
tags=pos_tag(tokenized_text)
print("Parts of speech taggings:",tags)
