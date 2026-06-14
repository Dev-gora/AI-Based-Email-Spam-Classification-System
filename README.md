# 🛡 Spam Message Classifier

A desktop GUI application that detects spam messages using **Naive Bayes** and **TF-IDF** — all in a single Python file with no external ML servers or internet required.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## ✨ Features

- Real-time spam/ham classification with confidence score
- Visual confidence bar (color-coded red/green)
- Dark-themed GUI built with Tkinter — no browser needed
- Trained on 50 labelled examples (25 spam + 25 ham) embedded in the script
- Custom lightweight stopword filter — no NLTK dependency
- Bigram support (`ngram_range=(1,2)`) for better phrase detection
- 80/20 train-test split with stratified sampling

---

## 🧠 How It Works

```
Raw Message
    ↓
Preprocessing  →  lowercase → strip punctuation → remove stopwords
    ↓
TF-IDF Vectorizer  →  converts text to weighted word importance scores
    ↓
Multinomial Naive Bayes  →  outputs class (spam/ham) + probability
    ↓
GUI displays verdict + confidence %
```

**Why Naive Bayes?**  
Fast, works great on small text datasets, and gives well-calibrated probability scores perfect for a confidence meter.

**Why TF-IDF over simple word counts?**  
Words like "claim", "winner", "free" are rare in normal messages but common in spam — TF-IDF rewards exactly that pattern.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/dev-gora/spam-classifier.git
cd spam-classifier

# Install dependencies (only 2 external packages)
pip install scikit-learn pandas
```

> `tkinter` and `re` ship with Python — nothing extra to install for the GUI.

### Run

```bash
python spam_classifier.py
```

The model trains instantly on launch, then the GUI opens automatically.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `scikit-learn` | TF-IDF vectorizer + Naive Bayes classifier |
| `pandas` | Dataset parsing |
| `tkinter` | GUI *(built into Python)* |
| `re` | Regex text cleaning *(built into Python)* |

---

## 📁 Project Structure

```
spam-classifier/
└── spam_classifier.py   # Entire project — dataset, model, and GUI in one file
```

---

## 🔧 Model Details

| Parameter | Value |
|---|---|
| Algorithm | Multinomial Naive Bayes |
| Vectorizer | TF-IDF |
| N-gram range | (1, 2) — unigrams + bigrams |
| Max features | 600 |
| Smoothing (alpha) | 0.5 |
| Train/Test split | 80% / 20% (stratified) |
| Training data | 50 labelled messages |

---

## 💡 Example Predictions

| Message | Result |
|---|---|
| `"Congratulations! You won a gift card. Claim now!"` | 🚨 SPAM |
| `"Are we still on for lunch tomorrow?"` | ✅ NOT SPAM |
| `"URGENT: Your bank account has been compromised."` | 🚨 SPAM |
| `"Can you send me the meeting notes?"` | ✅ NOT SPAM |

---

## 🛠 Extending the Project

**Add more training data** — just append more `message|label` rows to the `RAW_DATA` string inside the script. Use `spam` or `ham` as the label.

**Swap the model** — the `Pipeline` in `train_model()` makes it easy to drop in `LinearSVC` or `LogisticRegression` from scikit-learn.

**Load from a CSV file** — replace `pd.read_csv(StringIO(RAW_DATA...))` with `pd.read_csv("your_dataset.csv")`.

---

## 👤 Author

**Dev Gora**  
B.Tech CSE @ The NorthCap University  
[GitHub](https://github.com/dev-gora)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
