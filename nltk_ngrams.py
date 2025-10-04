def generate_ngrams(text,n):
    tokens=text.split()
    ngrams=[tuple(tokens [i:i + n]) for i in range (len(tokens)-n+1)]
    return ngrams

text=" The data set given satisfies the requirement for model generation.This is used in Data Science Lab"

bigrams=generate_ngrams(text,2)
fourgrams=generate_ngrams(text,4)

print("Ngrams is 2:",bigrams)
print("Ngrams is 4:",fourgrams)