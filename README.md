# Question Answering Chatbot — Transformer Models Comparison

A Natural Language Processing project that builds an extractive **Question Answering (QA) chatbot** by training and comparing five transformer architectures on the **SQuAD 2.0** dataset. A Flask web app wraps the trained models so users can upload documents and ask questions about them in natural language.

This project was completed as part of the Natural Language Processing module during our degree.

## Project Overview

The pipeline covers:

1. **Dataset** — SQuAD 2.0 (Stanford Question Answering Dataset)
2. **Data preprocessing** — JSON extraction, tokenization, train/validation split
3. **Model training & evaluation** — five transformer models compared:
   - **RoBERTa** (encoder)
   - **BERT** (encoder)
   - **ALBERT** (encoder)
   - **BART** (encoder–decoder)
   - **T5** (encoder–decoder)
4. **Evaluation** — per-model accuracy on validation set
5. **Web application** — Flask app for live document-based QA:
   - Upload `.pdf`, `.docx`, or `.txt` files
   - Select which model to use
   - Ask questions and receive extracted answers
   - **Word2Vec relevance scoring** filters out irrelevant questions

## Models Compared

| Model    | Architecture     | Size (approx.) |
|----------|------------------|----------------|
| ALBERT   | Encoder          | 46 MB          |
| BERT     | Encoder          | 417 MB         |
| RoBERTa  | Encoder          | 477 MB         |
| T5       | Encoder–Decoder  | 854 MB         |
| BART     | Encoder–Decoder  | 1.6 GB         |

> ⚠️ **The trained model weights are NOT included in this repository** (each exceeds GitHub's 100MB file limit). You must train them yourself using the notebook, or download equivalent pre-trained models from [Hugging Face](https://huggingface.co/models).

## Project Structure

```
.
├── NLP_Final_Version.ipynb           # Main notebook — training & evaluation
├── ChatBot-main/                     # Flask web application
│   ├── app.py                        # Flask server with QA endpoints
│   ├── requirements.txt              # Flask app dependencies
│   ├── README.txt                    # Original quick-run instructions
│   ├── static/                       # CSS, JS, images
│   ├── templates/                    # HTML templates (chat.html)
│   └── ChatBot-model/                # Trained model weights (NOT in repo)
│       ├── accuracy/                 # Accuracy reports
│       ├── T5_model/                 # ❌ excluded — train locally
│       ├── bart_model/               # ❌ excluded — train locally
│       ├── bert_model/               # ❌ excluded — train locally
│       ├── roberta_model/            # ❌ excluded — train locally
│       └── albert_model/             # ❌ excluded — train locally
├── .gitignore
└── README.md
```

## How to Run

### Option 1: Re-train models from the notebook

```bash
pip install transformers torch datasets numpy pandas matplotlib scikit-learn
jupyter notebook NLP_Final_Version.ipynb
```

Run all cells. The notebook downloads SQuAD 2.0 automatically and trains each model. Save the resulting models into `ChatBot-main/ChatBot-model/<model_name>/`.

### Option 2: Use pre-trained Hugging Face models

If you don't want to train from scratch, point the Flask app to standard Hugging Face checkpoints (e.g. `bert-large-uncased-whole-word-masking-finetuned-squad`) instead of the local paths in `app.py`.

### Run the Flask web app

```bash
cd ChatBot-main
pip install -r requirements.txt
pip install gensim PyPDF2 python-docx nltk scikit-learn
python app.py
```

Open the browser at the URL printed by Flask, upload a document, choose a model, and start asking questions.

## Tech Stack

- **Python 3**
- **PyTorch** — deep learning framework
- **Hugging Face Transformers** — model architectures and tokenizers
- **Flask** — web application server
- **Gensim** — Word2Vec embeddings for relevance scoring
- **NLTK** — tokenization, stopwords, lemmatization
- **PyPDF2 / python-docx** — document parsing
- **scikit-learn** — cosine similarity for relevance scoring

## Dataset

**SQuAD 2.0** (Stanford Question Answering Dataset) — over 100,000 question–answer pairs based on Wikipedia articles, including 50,000+ unanswerable questions.
- Source: [https://rajpurkar.github.io/SQuAD-explorer/](https://rajpurkar.github.io/SQuAD-explorer/)
