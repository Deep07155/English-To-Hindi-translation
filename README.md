# Anuvaad AI — English to Hindi Translator

A neural machine translation application built with PyTorch and Streamlit. Uses a bidirectional LSTM encoder, LSTM decoder, Luong dot-product attention and BPE tokenization trained on the IIT Bombay English–Hindi corpus.

# Live App - https://anuvaad-ai.streamlit.app/ 

## Features
- Light-first interface with a direct in-app light/dark theme button (session-local CSS styling)
- CPU inference, example sentences, token validation, session history and text export

## Setup
1. Export the original `model_resources` files from Kaggle and place them in the same named directory here. See its README. Model files are not included in this starter package.
2. Use Python 3.12 on Windows or Linux.
3. Run `python -m venv .venv`, activate it (`.venv\\Scripts\\activate` on Windows CMD or `source .venv/bin/activate` on Linux), then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model evaluation (uploaded notebook)
BLEU: 9.58; chrF: 32.45; test coverage: 1833/2507 (73.12%). Scores cover retained pairs only. Maximum source length: 38 BPE tokens excluding SOS/EOS. The model is experimental and may mistranslate text.

## Structure
- `app.py`: Streamlit interface
- `model.py`: CPU model loading and inference
- `English-To-Hindi-Seq2Seq.ipynb`: original trained Model File
- `model_resources/`: original checkpoint, tokenizers, configuration and optional evaluation
- `.streamlit/config.toml`: light-first styling
