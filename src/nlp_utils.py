import spacy
from nltk.tokenize import sent_tokenize
import nltk

nltk.download("punkt_tab", quiet=True)
nlp = spacy.load("en_core_web_sm")

def named_entities(text: str):
    """Extract named entities using spaCy."""
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

def split_sentences(text: str):
    """Split into sentences using NLTK."""
    return sent_tokenize(text)

def chunk_text(text: str, chunk_size=100):
    """Split long text into smaller chunks."""
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
