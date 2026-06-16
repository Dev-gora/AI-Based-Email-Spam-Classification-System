"""
╔══════════════════════════════════════════════════════════════╗
║         SPAM MESSAGE CLASSIFIER WITH GUI                     ║
║         Built with Naive Bayes + TF-IDF + Tkinter            ║
╚══════════════════════════════════════════════════════════════╝

HOW TO RUN:
-----------
1. Install required libraries (one-time):
       pip install scikit-learn pandas

2. Run the script:
       python spam_classifier.py

REQUIRED LIBRARIES:
-------------------
  scikit-learn  → ML model (Naive Bayes + TF-IDF)
  pandas        → Dataset handling
  tkinter       → GUI  (ships with Python — nothing to install)
  re            → Regex text cleaning  (ships with Python)
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────
import re
import tkinter as tk
from io import StringIO

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ─────────────────────────────────────────────
# DATASET  (pipe-separated so commas inside
# messages don't break the CSV parser)
# 50 labelled examples: 25 spam + 25 ham
# ─────────────────────────────────────────────
RAW_DATA = """message|label
Congratulations! You have won a 1000 dollar gift card. Click here to claim now!|spam
Are we still on for lunch tomorrow?|ham
URGENT: Your bank account has been compromised. Verify immediately.|spam
Can you send me the meeting notes from today?|ham
FREE iPhone 15 Pro! Limited time offer. Text WIN to 7777|spam
Don't forget mom's birthday is next Sunday!|ham
You have been selected for an exclusive reward. Call now!|spam
The project deadline has been moved to Friday.|ham
Get rich quick! Earn 5000 a week working from home. No experience needed.|spam
I'll be 10 minutes late to the call — heads up.|ham
WINNER! You are our lucky draw champion. Claim prize now!|spam
Can you review my code before I push it?|ham
Your subscription is expiring. Renew now to avoid service charges.|spam
What time does the party start tonight?|ham
Special discount! Buy 2 get 3 free only today. Limited stock!|spam
Just finished reading that book you recommended — loved it!|ham
Act now! Exclusive offer for selected customers only. Don't miss out!|spam
Are you coming to the game this weekend?|ham
Your loan application is approved! Get cash instantly. No paperwork.|spam
Please share the grocery list when you get a chance.|ham
Hot singles in your area want to meet you tonight!|spam
I left my umbrella at your place; can I pick it up tomorrow?|ham
Earn extra income online — proven method zero investment required!|spam
The coffee machine in the office is broken again.|ham
You owe taxes. Pay immediately or face legal action. Call our helpline.|spam
Happy birthday! Hope you have an amazing day!|ham
CHEAP Meds! No prescription needed. Order now for discreet delivery!|spam
Let me know when you're free to chat.|ham
ALERT: Unusual login detected on your account. Verify now or get locked out.|spam
Thank you so much for helping me move last weekend!|ham
You have a pending payment of 500 dollars. Click to process now.|spam
Dinner at 7 works for me. See you then!|ham
Claim your free vacation package now! Only 5 spots left.|spam
The presentation went really well — thanks for the tip!|ham
FINAL NOTICE: Your account will be deactivated. Respond immediately.|spam
Can you recommend a good restaurant near downtown?|ham
Exclusive deal just for you: 90 percent off luxury watches. Buy now!|spam
I'll handle the report — don't worry about it.|ham
You've been pre-approved for a 10000 dollar loan. No credit check needed!|spam
Let's catch up soon — it's been too long!|ham
Win big! Enter our sweepstakes and claim thousands in cash prizes.|spam
I think I left my charger at the office.|ham
Make money from home — 500 dollars per day guaranteed. Join for free!|spam
Just checking in to see how you're doing.|ham
You qualify for a government stimulus check. Verify today!|spam
I attached the files you asked for in the email.|ham
Buy followers likes and views — instant delivery best price!|spam
The kids had a great time at the park today.|ham
Lose 30 pounds in 30 days — guaranteed results or your money back!|spam
See you at the standup tomorrow morning!|ham
"""


# ─────────────────────────────────────────────
# LIGHTWEIGHT STOPWORD LIST  (no NLTK needed)
# ─────────────────────────────────────────────
STOPWORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
    "they", "them", "what", "which", "who", "this", "that", "these",
    "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "can", "could", "a", "an", "the", "and",
    "but", "or", "if", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "than", "so", "no", "not",
    "just", "also", "then", "when", "where", "how", "all", "both",
    "each", "more", "most", "other", "some", "such", "very", "s", "t",
}


# ─────────────────────────────────────────────
# 1. TEXT PREPROCESSING
# ─────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """
    Normalise raw text before vectorisation.

    Steps:
      1. Lowercase          — 'FREE' becomes 'free'
      2. Strip non-alphanum — punctuation and symbols removed
      3. Drop stopwords     — 'the', 'is', 'at' discarded
      4. Rejoin tokens
    """
    text   = text.lower()                                 # Step 1
    text   = re.sub(r"[^a-z0-9\s]", " ", text)           # Step 2
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]   # Step 3
    return " ".join(tokens)                               # Step 4


# ─────────────────────────────────────────────
# 2. TRAIN THE MODEL
# ─────────────────────────────────────────────
def train_model():
    """
    Build and train a TF-IDF → Naive Bayes pipeline.

    Why Naive Bayes?
      • Very fast on text data.
      • Works well even with small datasets.
      • Returns well-calibrated class probabilities (great for confidence %).

    Why TF-IDF?
      • TF  (Term Frequency)          : rewards words that appear often in a message.
      • IDF (Inverse Document Freq.)  : penalises words common across ALL messages.
      • Combined: rare-but-spam-typical words like 'claim', 'winner' score high.

    Returns
    -------
    model    : trained sklearn Pipeline
    accuracy : float — share of correct predictions on the held-out test set
    """
    df          = pd.read_csv(StringIO(RAW_DATA.strip()), sep="|")
    df["clean"] = df["message"].apply(preprocess_text)

    X = df["clean"]
    y = df["label"]

    # 80 % train / 20 % test  — stratify keeps spam:ham ratio equal in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline: TF-IDF vectoriser → Multinomial Naive Bayes classifier
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=600)),
        ("clf",   MultinomialNB(alpha=0.5)),
    ])

    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy


# ─────────────────────────────────────────────
# 3. PREDICT A SINGLE MESSAGE
# ─────────────────────────────────────────────
def predict_message(model, text: str):
    """
    Classify one raw message.

    Returns
    -------
    label      : 'spam' or 'ham'
    confidence : float 0–100  (probability of the predicted class)
    is_spam    : bool
    """
    clean   = preprocess_text(text)
    label   = model.predict([clean])[0]
    proba   = model.predict_proba([clean])[0]

    classes   = list(model.classes_)
    spam_prob = proba[classes.index("spam")] * 100

    confidence = spam_prob if label == "spam" else (100.0 - spam_prob)
    return label, round(confidence, 1), label == "spam"


# ─────────────────────────────────────────────
# 4. GUI APPLICATION
# ─────────────────────────────────────────────
class SpamClassifierApp:
    """
    Dark-themed Tkinter GUI for the Spam Classifier.

    Layout:
    ┌──────────────────────────────────────┐
    │  🛡  Spam Classifier   (header)      │
    │  Naive Bayes · TF-IDF · 50 msgs      │
    │  Model Accuracy → XX.X%              │
    ├──────────────────────────────────────┤
    │  ✏  Enter a message to classify:     │
    │  ┌──────────────────────────────┐    │
    │  │  text area (5 rows)          │    │
    │  └──────────────────────────────┘    │
    │  [ 🔍 Classify ]   [ ✕ Clear ]       │
    ├──────────────────────────────────────┤
    │  📊 Result:  🚨 SPAM  /  ✅ NOT SPAM │
    │  Confidence: 97.3%                   │
    │  ████████████░░░░░░░  97%  (bar)     │
    ├──────────────────────────────────────┤
    │  ℹ  How it works  (4-row info panel) │
    └──────────────────────────────────────┘
    """

    # ── Colour palette ───────────────────────
    BG         = "#0f1117"   # deep navy background
    CARD       = "#1a1d27"   # card surface
    BORDER     = "#2a2d3a"   # subtle border lines
    SPAM_CLR   = "#ff4d6d"   # red  — spam verdict
    HAM_CLR    = "#43d982"   # green — ham verdict
    BLUE       = "#4f8ef7"   # accent / primary button
    BLUE_HOVER = "#3a6fdf"   # button hover
    TEXT       = "#e8eaf0"   # primary text
    MUTED      = "#6b7280"   # placeholder / secondary text

    def __init__(self, root, model, accuracy):
        self.root     = root
        self.model    = model
        self.accuracy = accuracy
        self._placeholder = "Type or paste a message here…"
        self._setup_window()
        self._build_ui()

    # ────────────────────────────────────────
    def _setup_window(self):
        self.root.title("Spam Message Classifier")
        self.root.geometry("680x800")
        self.root.resizable(False, False)
        self.root.configure(bg=self.BG)
        # Centre on screen
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth()  - 680) // 2
        y = (self.root.winfo_screenheight() - 800) // 2
        self.root.geometry(f"680x800+{x}+{y}")

    # ────────────────────────────────────────
    def _build_ui(self):

        # ── Header ──────────────────────────
        hdr = tk.Frame(self.root, bg=self.BG)
        hdr.pack(fill="x", padx=30, pady=(28, 0))

        tk.Label(
            hdr, text="🛡  Spam Classifier",
            font=("Courier", 22, "bold"),
            fg=self.BLUE, bg=self.BG,
        ).pack(anchor="w")

        tk.Label(
            hdr, text="Naive Bayes · TF-IDF · Trained on 50 labelled messages",
            font=("Courier", 10),
            fg=self.MUTED, bg=self.BG,
        ).pack(anchor="w", pady=(2, 0))

        tk.Label(
            hdr, text=f"Model Accuracy  →  {self.accuracy * 100:.1f}%",
            font=("Courier", 10, "bold"),
            fg=self.HAM_CLR, bg=self.BG,
        ).pack(anchor="w", pady=(5, 0))

        self._divider()

        # ── Message input ───────────────────
        self._section_label("✏  Enter a message to classify:")

        input_card = tk.Frame(
            self.root, bg=self.CARD,
            highlightbackground=self.BORDER, highlightthickness=1,
        )
        input_card.pack(fill="x", padx=30, pady=(6, 0))

        self.txt = tk.Text(
            input_card, height=5, wrap="word",
            font=("Courier", 12),
            fg=self.MUTED, bg=self.CARD,
            insertbackground=self.BLUE,
            relief="flat", padx=14, pady=10, borderwidth=0,
        )
        self.txt.pack(fill="x")
        self.txt.insert("1.0", self._placeholder)
        self.txt.bind("<FocusIn>",  self._on_focus_in)
        self.txt.bind("<FocusOut>", self._on_focus_out)

        # ── Buttons ─────────────────────────
        btn_row = tk.Frame(self.root, bg=self.BG)
        btn_row.pack(fill="x", padx=30, pady=14)

        self.btn_classify = tk.Button(
            btn_row, text="  🔍  Classify Message  ",
            font=("Courier", 12, "bold"),
            fg="#ffffff", bg=self.BLUE,
            activebackground=self.BLUE_HOVER, activeforeground="#ffffff",
            relief="flat", cursor="hand2", padx=20, pady=10,
            command=self._classify,
        )
        self.btn_classify.pack(side="left")
        self.btn_classify.bind("<Enter>", lambda _: self.btn_classify.config(bg=self.BLUE_HOVER))
        self.btn_classify.bind("<Leave>", lambda _: self.btn_classify.config(bg=self.BLUE))

        btn_clear = tk.Button(
            btn_row, text="  ✕  Clear  ",
            font=("Courier", 12),
            fg=self.MUTED, bg=self.CARD,
            activebackground=self.BORDER, activeforeground=self.TEXT,
            relief="flat", cursor="hand2", padx=20, pady=10,
            command=self._clear,
        )
        btn_clear.pack(side="left", padx=(10, 0))

        self._divider()

        # ── Result panel ────────────────────
        self._section_label("📊  Classification Result:")

        result_card = tk.Frame(
            self.root, bg=self.CARD,
            highlightbackground=self.BORDER, highlightthickness=1,
        )
        result_card.pack(fill="x", padx=30, pady=(6, 0))

        self.lbl_verdict = tk.Label(
            result_card, text="—",
            font=("Courier", 30, "bold"),
            fg=self.MUTED, bg=self.CARD, pady=10,
        )
        self.lbl_verdict.pack()

        self.lbl_conf = tk.Label(
            result_card, text="Confidence: —",
            font=("Courier", 12),
            fg=self.MUTED, bg=self.CARD,
        )
        self.lbl_conf.pack(pady=(0, 6))

        bar_wrap = tk.Frame(result_card, bg=self.CARD, padx=20, pady=4)
        bar_wrap.pack(fill="x")

        self.canvas = tk.Canvas(
            bar_wrap, height=18, bg=self.BORDER,
            highlightthickness=0, relief="flat",
        )
        self.canvas.pack(fill="x", pady=(0, 12))

        self._divider()

        # ── Info panel ──────────────────────
        self._section_label("ℹ  How it works:")

        info_card = tk.Frame(
            self.root, bg=self.CARD,
            highlightbackground=self.BORDER, highlightthickness=1,
        )
        info_card.pack(fill="x", padx=30, pady=(6, 24))

        rows = [
            ("Spam Detection",
             "Identifies unwanted messages using statistical patterns learned from examples."),
            ("Naive Bayes",
             "Fast probabilistic classifier — great for text; gives calibrated confidence scores."),
            ("TF-IDF",
             "Converts words into importance scores; rare-but-spam-typical words score highest."),
            ("Preprocessing",
             "Lowercase → strip punctuation → remove stopwords → feed to TF-IDF vectoriser."),
        ]
        for title, desc in rows:
            row = tk.Frame(info_card, bg=self.CARD)
            row.pack(fill="x", padx=14, pady=5)
            tk.Label(
                row, text=f"▸ {title}:",
                font=("Courier", 10, "bold"),
                fg=self.BLUE, bg=self.CARD, width=16, anchor="w",
            ).pack(side="left")
            tk.Label(
                row, text=desc,
                font=("Courier", 10),
                fg=self.MUTED, bg=self.CARD,
                anchor="w", wraplength=440, justify="left",
            ).pack(side="left", padx=(4, 0))

    # ── Widget helpers ───────────────────────
    def _divider(self):
        tk.Frame(self.root, bg=self.BORDER, height=1).pack(fill="x", padx=30, pady=12)

    def _section_label(self, text):
        tk.Label(
            self.root, text=text,
            font=("Courier", 11, "bold"),
            fg=self.TEXT, bg=self.BG,
        ).pack(anchor="w", padx=30)

    # ── Placeholder behaviour ────────────────
    def _on_focus_in(self, _=None):
        if self.txt.get("1.0", "end-1c") == self._placeholder:
            self.txt.delete("1.0", "end")
            self.txt.config(fg=self.TEXT)

    def _on_focus_out(self, _=None):
        if not self.txt.get("1.0", "end-1c").strip():
            self.txt.insert("1.0", self._placeholder)
            self.txt.config(fg=self.MUTED)

    # ── Clear ────────────────────────────────
    def _clear(self):
        self.txt.delete("1.0", "end")
        self._on_focus_out()
        self.lbl_verdict.config(text="—",              fg=self.MUTED)
        self.lbl_conf.config   (text="Confidence: —",  fg=self.MUTED)
        self.canvas.delete("all")

    # ── Classify ─────────────────────────────
    def _classify(self):
        raw = self.txt.get("1.0", "end-1c").strip()

        if not raw or raw == self._placeholder:
            self.lbl_verdict.config(text="⚠  Please enter a message first", fg="#f5a623")
            return

        label, confidence, is_spam = predict_message(self.model, raw)

        verdict_text  = "🚨  SPAM"     if is_spam else "✅  NOT SPAM"
        verdict_color = self.SPAM_CLR  if is_spam else self.HAM_CLR

        self.lbl_verdict.config(text=verdict_text,                 fg=verdict_color)
        self.lbl_conf.config   (text=f"Confidence:  {confidence}%", fg=verdict_color)
        self._draw_bar(confidence / 100, verdict_color)

    # ── Confidence bar ───────────────────────
    def _draw_bar(self, ratio: float, color: str):
        """Fill a canvas rectangle proportional to confidence level."""
        self.canvas.update_idletasks()
        w = self.canvas.winfo_width()
        h = 18
        self.canvas.delete("all")
        fill_w = max(4, int(w * ratio))
        self.canvas.create_rectangle(0, 0, fill_w, h, fill=color, outline="")
        self.canvas.create_text(
            w // 2, h // 2,
            text=f"{int(ratio * 100)}%",
            fill="#ffffff",
            font=("Courier", 9, "bold"),
        )


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  SPAM MESSAGE CLASSIFIER")
    print("  Training model … please wait")
    print("=" * 55)

    model, accuracy = train_model()
    print(f"  Model trained  |  Test accuracy: {accuracy * 100:.1f}%")
    print("  Launching GUI …")
    print("=" * 55)

    root = tk.Tk()
    SpamClassifierApp(root, model, accuracy)
    root.mainloop()


if __name__ == "__main__":
    main()
