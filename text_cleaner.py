from nltk import sent_tokenize
from gensim.models import Word2Vec
from nltk.tokenize import sent_tokenize

def text_cleaner(filename):
    # load text
    file = open(filename, 'rt')
    text = file.read()

    #create whitespace between words using split
    words = text.split()

    #lower case all words
    words = [word.lower() for word in words]

    # remove punctuation from each word
    import string
    table = str.maketrans('', '', string.punctuation)
    stripped = [w.translate(table) for w in words]

    #split into sentences

    tokens = sent_tokenize(text)
    # stemming of words

    print(tokens)

    file.close()

def Word2Vec(words):
    model = Word2Vec(
        sentences,
        vector_size=100,  # dimensions of the embeddings
        window=5,  # context window size
        min_count=1,  # minimum word frequency to include
        workers=4  # parallelism
    )