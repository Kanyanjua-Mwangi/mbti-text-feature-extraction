# MBTI Text Feature Extraction & Classification Pipeline  
From Raw Forum Posts to Tuned Sparse Features

## Overview

This project provides a complete, reproducible end-to-end pipeline for traditional text feature engineering on the Myers-Briggs Type Indicator (MBTI) forum posts dataset.

It demonstrates core concepts in classic NLP:

- Text cleaning, tokenization, and post expansion  
- Manual bag-of-words and n-gram construction  
- Vocabulary analysis and long-tail distribution (Zipf's law)  
- Hypothesis testing: introvert vs extrovert pronoun usage ("I" vs "you")  
- Production-grade vectorization with `CountVectorizer` tuning  
- Practical impact of `min_df`, `max_df`, `ngram_range`, `stop_words`

The final tuned vectorizer produces a clean, sparse document-term matrix ready for downstream classification (e.g. Naive Bayes, Logistic Regression, SVM).

## Project Structure
mbti-text-feature-extraction/
├── README.md                  # This file
├── mbti-feature-extraction.ipynb  # Main Jupyter notebook: cleaning → vectorization → analysis
├── requirements.txt           # Python dependencies
└── data/                      # (gitignored) – place raw dataset here if desired
    └── mbti_train.csv         # Original source (or download from Explore-AI link)


## Requirements

- Python 3.8+
- Jupyter Notebook / JupyterLab
- Libraries:
  - `scikit-learn`
  - `pandas`
  - `numpy`
  - `nltk`
  - `matplotlib` / `seaborn` (for visualizations)

## Installation

1. Clone the repository

   ```bash
   git clone https://github.com/Kanyanjua/mbti-text-feature-extraction.git
   cd mbti-text-feature-extraction

2. Install dependencies

   pip install -r requirements.txt

3. Or use a virtual environment:Bash

   python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

4. Download NLTK data (run once in notebook or terminal)

import nltk
nltk.download('punkt')

## Dataset

- **Name**: MBTI Personality Types Forum Posts  
- **Source**: Explore-AI public dataset (classification sprint)  
  [https://raw.githubusercontent.com/Explore-AI/Public-Data/master/Data/classification_sprint/mbti_train.csv](https://raw.githubusercontent.com/Explore-AI/Public-Data/master/Data/classification_sprint/mbti_train.csv)  
- **Size**: ~8,675 rows (original concatenated format) → expands to ~100k–300k individual posts after splitting  
- **Columns**:  
  - `type`: 16 MBTI personality classes (e.g. INFJ, ENTP, INTJ, ...)  
  - `posts`: concatenated forum messages separated by `|||`  
- **Difficulty**: High noise and imbalance typical of real forum data  
  (URLs, typos, emoticons, slang, keyboard artifacts, class imbalance)

## Key Results & Takeaways

- ~81,000 hapax legomena (~70–75% of vocabulary) cover only **~1–3%** of total tokens → strong justification for `min_df=5–10`  
- Words appearing ≥10 times (~18,000 terms) account for **97.5%** of all tokens → classic Zipf's law behavior  
- Tuned `CountVectorizer` reduces vocabulary from ~100k+ to **~20–30k** features while retaining **>95%** of signal  
- Weak statistical evidence for introverts overusing "I" or extroverts overusing "you" after controlling for corpus proportions  
  → Type-label self-reference and preprocessing artifacts dominated chi-square signals  

**Recommended final vectorizer configuration**

vect = CountVectorizer(  
    stop_words='english', min_df=5, max_df=0.85,  
    ngram_range=(1, 2), tokenizer=lambda x: x, lowercase=False,  
    max_features=25000  
)

## Running the Notebook

1. Open `mbti-feature-extraction.ipynb` in Jupyter Notebook or JupyterLab  
2. Run cells sequentially  
3. Follow the main sections:

   - Data loading & expansion  
   - Cleaning & tokenization  
   - Vocabulary analysis & rare-word filtering  
   - Manual vs automated feature extraction  
   - Pronoun hypothesis testing  
   - `CountVectorizer` tuning & final matrix creation

## Takeaway

On noisy, real-world forum text like MBTI posts, **careful preprocessing and vocabulary pruning** (`min_df`, `max_df`, stop words) usually matter more than complex features (trigrams, TF-IDF).  

Sparse bag-of-words + bigrams remains a **fast, interpretable, and surprisingly effective baseline** — even in 2026.

## Next Steps & Extensions

- Train baseline classifiers (MultinomialNB, LogisticRegression, LinearSVC)  
- Compare unigram vs bigram performance (accuracy, macro-F1)  
- Visualize feature importance / top n-grams per type  
- Try TF-IDF weighting vs raw counts  
- Test lightweight transformer embeddings (MiniLM, DistilBERT)  
- Address class imbalance (SMOTE, class weights)  
- Cross-validate and report per-type confusion matrix

## Resources

- [scikit-learn text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)  
- [NLTK tokenization documentation](https://www.nltk.org/api/nltk.tokenize.html)  
- Original dataset: [Explore-AI GitHub public data](https://github.com/Explore-AI/Public-Data)


