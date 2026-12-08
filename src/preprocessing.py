import string
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

stopwords = {"is", "am", "are", "the", "a", "an", "of", "in","on", "and", "to", "i", "you", "he", "she", "this", "these", "do", "was", "were"}

negations = {"not", "no", "never"}

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

def preprocess_text(text):
    text = text.lower()
    text = " ".join(text.split())

    for p in string.punctuation:
        if p == "'":
            continue
        text = text.replace(p, "")

    tokens = text.split()
    tokens = [word for word in tokens
              if word not in stopwords or word in negations]
    tagged_words = pos_tag(tokens)
    processed = []
    for word, tag in tagged_words:
        pos = get_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(word, pos)
        processed.append(lemma)

    return processed

# text = "The students are studying NLP. I do not like bad models!"
# print(preprocess_text(text))
