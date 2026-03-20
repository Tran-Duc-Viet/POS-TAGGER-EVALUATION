# POS tagger

import nltk
from nltk.corpus import brown
from nltk import pos_tag_sents
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

import spacy
from spacy.tokens import Doc

# Download resources
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('brown')
nltk.download('punkt')
nltk.download('universal_tagset')

# Load Brown corpus
sentences = brown.sents()

true_tags = []
for sentence in brown.tagged_sents(tagset="universal"):
    true_tags.extend(tag for _, tag in sentence)

# Evaluation function
def report_evaluation(true, predicted):
    accuracy = accuracy_score(true, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, average='macro', zero_division=0
    )
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')

# NLTK tagger
predicted_tags = []
for sentence in pos_tag_sents(sentences, tagset="universal"):
    predicted_tags.extend(tag for _, tag in sentence)

print("NLTK POS tagger evaluation:")
report_evaluation(true_tags, predicted_tags)

# spaCy tagger
nlp = spacy.load('en_core_web_sm', disable=["parser", "ner", "lemmatizer"])

SPACY_TO_BROWN = {
    "PART": "PRT",
    "PUNCT": ".",
    "AUX": "VERB",
    "CCONJ": "CONJ",
    "SCONJ": "CONJ",
    "PROPN": "NOUN",
    "INTJ": "X",
    "SYM": "X"
}

def normalize_spacy_tag(tag):
    return SPACY_TO_BROWN.get(tag, tag)

predicted_tags_spacy = []
docs = (Doc(nlp.vocab, words=sent) for sent in sentences)

print("Start tagging with spaCy:")
for doc in nlp.pipe(docs, batch_size=5000):
    predicted_tags_spacy.extend(normalize_spacy_tag(t.pos_) for t in doc)

print("spaCy POS tagger evaluation:")
report_evaluation(true_tags, predicted_tags_spacy)