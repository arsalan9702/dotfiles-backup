import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("""
    # HMM Part-of-Speech Tagger — Forward-Backward Algorithm
    ### Brown Corpus | Transition Matrix | Emission Matrix | POS Tagging
    The **Forward-Backward algorithm** computes the posterior probability of each
    tag at each position given the entire sentence, then picks the most likely tag
    per word.
    """)
    return (mo,)


# ─────────────────────────────────────────────
# CELL 1 — Imports
# ─────────────────────────────────────────────
@app.cell
def _():
    import nltk
    import numpy as np
    from collections import Counter

    nltk.download("brown",             quiet=True)
    nltk.download("universal_tagset",  quiet=True)
    nltk.download("punkt",             quiet=True)

    print("Imports OK")
    return Counter, nltk, np


# ─────────────────────────────────────────────
# CELL 2 — Load Brown Corpus (small slice)
# ─────────────────────────────────────────────
@app.cell
def _(nltk):
    from nltk.corpus import brown

    brown_sents_2 = brown.tagged_sents(tagset="universal")[:2000]
    brown_words_2 = brown.tagged_words(tagset="universal")[:40000]

    print(f"Sentences : {len(brown_sents_2)}")
    print(f"Words     : {len(brown_words_2)}")
    print(f"Sample    : {brown_sents_2[0][:5]}")
    return brown, brown_sents_2, brown_words_2


# ─────────────────────────────────────────────
# CELL 3 — Vocabulary and Tag Set
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_words_2):
    all_tags_3  = [t for _, t in brown_words_2]
    all_words_3 = [w for w, _ in brown_words_2]

    unique_tags_3  = sorted(set(all_tags_3))
    vocab_counts_3 = Counter(all_words_3)

    FREQ_THRESH_3 = 2
    known_vocab_3 = {w for w, c in vocab_counts_3.items() if c >= FREQ_THRESH_3}

    print(f"Unique tags : {unique_tags_3}")
    print(f"Vocab size  : {len(known_vocab_3)}")
    return (
        FREQ_THRESH_3,
        all_tags_3,
        all_words_3,
        known_vocab_3,
        unique_tags_3,
        vocab_counts_3,
    )


# ─────────────────────────────────────────────
# CELL 4 — Transition Counts
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_sents_2):
    START_4 = "<START>"
    END_4   = "<END>"

    trans_counts_4  = Counter()
    tag_unigrams_4  = Counter()

    for sent_4 in brown_sents_2:
        prev_4 = START_4
        tag_unigrams_4[START_4] += 1
        for _, tag_4 in sent_4:
            trans_counts_4[(prev_4, tag_4)] += 1
            tag_unigrams_4[tag_4] += 1
            prev_4 = tag_4
        trans_counts_4[(prev_4, END_4)] += 1

    print(f"NOUN → VERB : {trans_counts_4[('NOUN','VERB')]}")
    print(f"DET  → NOUN : {trans_counts_4[('DET','NOUN')]}")
    return END_4, START_4, tag_unigrams_4, trans_counts_4


# ─────────────────────────────────────────────
# CELL 5 — Transition Matrix A  (add-1 smoothing)
# ─────────────────────────────────────────────
@app.cell
def _(END_4, START_4, np, tag_unigrams_4, trans_counts_4, unique_tags_3):
    all_tags_ext_5 = [START_4] + unique_tags_3 + [END_4]
    tag_to_idx_5   = {t: i for i, t in enumerate(all_tags_ext_5)}
    n_ext_5        = len(all_tags_ext_5)

    A_raw_5 = np.zeros((n_ext_5, n_ext_5))
    for (tf_5, tt_5), cnt_5 in trans_counts_4.items():
        A_raw_5[tag_to_idx_5[tf_5], tag_to_idx_5[tt_5]] = cnt_5

    A_smooth_5 = A_raw_5 + 1.0
    A_5        = A_smooth_5 / A_smooth_5.sum(axis=1, keepdims=True)

    # Print 12×12
    inner_idx_5 = [tag_to_idx_5[t] for t in unique_tags_3]
    A_12_5      = A_5[np.ix_(inner_idx_5, inner_idx_5)]
    cw_5        = 7
    hdr_5       = f"{'':10s}" + "".join(f"{t:>{cw_5}}" for t in unique_tags_3)
    print("Transition Matrix A  (12×12,  P(col | row)):\n")
    print(hdr_5)
    print("-" * len(hdr_5))
    for i_5, rt_5 in enumerate(unique_tags_3):
        print(f"{rt_5:10s}" + "".join(f"{A_12_5[i_5,j_5]:>{cw_5}.4f}" for j_5 in range(12)))

    print(f"\nP(VERB | NOUN) = {A_5[tag_to_idx_5['NOUN'], tag_to_idx_5['VERB']]:.4f}")
    print(f"P(NOUN | DET)  = {A_5[tag_to_idx_5['DET'],  tag_to_idx_5['NOUN']]:.4f}")
    return (
        A_12_5,
        A_5,
        A_raw_5,
        A_smooth_5,
        all_tags_ext_5,
        cw_5,
        hdr_5,
        inner_idx_5,
        n_ext_5,
        tag_to_idx_5,
    )


# ─────────────────────────────────────────────
# CELL 6 — Emission Counts
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_words_2, known_vocab_3):
    emission_counts_6 = Counter()

    for word_6, tag_6 in brown_words_2:
        surf_6 = word_6.lower() if word_6.lower() in known_vocab_3 else "<UNK>"
        emission_counts_6[(tag_6, surf_6)] += 1

    print(f"(NOUN, 'time') : {emission_counts_6[('NOUN','time')]}")
    print(f"(VERB, 'runs') : {emission_counts_6[('VERB','runs')]}")
    return (emission_counts_6,)


# ─────────────────────────────────────────────
# CELL 7 — Emission Matrix B  (add-1 smoothing)
# ─────────────────────────────────────────────
@app.cell
def _(
    emission_counts_6,
    known_vocab_3,
    np,
    tag_to_idx_5,
    unique_tags_3,
):
    all_obs_7     = sorted(known_vocab_3 | {"<UNK>"})
    word_to_idx_7 = {w: i for i, w in enumerate(all_obs_7)}
    n_obs_7       = len(all_obs_7)
    n_states_7    = len(unique_tags_3)

    def _build_B():
        B_r = np.zeros((n_states_7, n_obs_7))
        for (tg_b, wd_b), cnt_b in emission_counts_6.items():
            if tg_b in tag_to_idx_5 and wd_b in word_to_idx_7:
                B_r[unique_tags_3.index(tg_b), word_to_idx_7[wd_b]] = cnt_b
        B_s = B_r + 1.0
        return B_s / B_s.sum(axis=1, keepdims=True)

    B_7 = _build_B()

    print(f"Emission Matrix shape : {B_7.shape}")
    print(f"P('time' | NOUN) = {B_7[unique_tags_3.index('NOUN'), word_to_idx_7.get('time',0)]:.6f}")
    print(f"P('runs' | VERB) = {B_7[unique_tags_3.index('VERB'), word_to_idx_7.get('runs',0)]:.6f}")

    # Print 12×12 (best non-punct word per tag as columns)
    punct_7  = {",",".",";","?","!","--","(",")",":","''","``","<UNK>"}
    cols_7   = []
    for tg_7 in unique_tags_3:
        ri_7 = unique_tags_3.index(tg_7)
        fi_7 = [i for i in np.argsort(B_7[ri_7])[::-1] if all_obs_7[i] not in punct_7]
        cols_7.append(all_obs_7[fi_7[0]])

    cw_7  = 12
    hdr_7 = f"{'TAG':8s}" + "".join(f"{w:>{cw_7}}" for w in cols_7)
    print("\nEmission Matrix B  (12 tags × 12 top words,  P(word | tag)):\n")
    print(hdr_7)
    print("-" * len(hdr_7))
    for tg_7 in unique_tags_3:
        ri_7 = unique_tags_3.index(tg_7)
        print(f"{tg_7:8s}" + "".join(
            f"{B_7[ri_7, word_to_idx_7.get(w, word_to_idx_7['<UNK>'])]:>{cw_7}.5f}"
            for w in cols_7
        ))
    return (
        B_7,
        all_obs_7,
        cols_7,
        cw_7,
        hdr_7,
        n_obs_7,
        n_states_7,
        punct_7,
        word_to_idx_7,
    )


# ─────────────────────────────────────────────
# CELL 8 — Forward Pass
# ─────────────────────────────────────────────
@app.cell
def _(A_5, B_7, END_4, START_4, known_vocab_3, np, tag_to_idx_5, unique_tags_3, word_to_idx_7):
    def forward_pass(words):
        """
        words : list of lowercase surface strings (already <UNK>-mapped)
        Returns alpha array of shape (N, T)
          alpha[s, t] = P(o_1..o_t, q_t = s)
        """
        T = len(words)
        N = len(unique_tags_3)
        alpha = np.zeros((N, T))

        # Initialise
        w0 = word_to_idx_7.get(words[0], word_to_idx_7["<UNK>"])
        for s in range(N):
            alpha[s, 0] = (A_5[tag_to_idx_5[START_4], tag_to_idx_5[unique_tags_3[s]]]
                           * B_7[s, w0])

        # Recursion
        for t in range(1, T):
            wt = word_to_idx_7.get(words[t], word_to_idx_7["<UNK>"])
            for s in range(N):
                alpha[s, t] = (
                    sum(alpha[prev_s, t-1]
                        * A_5[tag_to_idx_5[unique_tags_3[prev_s]], tag_to_idx_5[unique_tags_3[s]]]
                        for prev_s in range(N))
                    * B_7[s, wt]
                )
        return alpha

    print("forward_pass() defined")
    return (forward_pass,)


# ─────────────────────────────────────────────
# CELL 9 — Backward Pass
# ─────────────────────────────────────────────
@app.cell
def _(A_5, B_7, END_4, known_vocab_3, np, tag_to_idx_5, unique_tags_3, word_to_idx_7):
    def backward_pass(words):
        """
        words : list of lowercase surface strings (already <UNK>-mapped)
        Returns beta array of shape (N, T)
          beta[s, t] = P(o_{t+1}..o_T | q_t = s)
        """
        T = len(words)
        N = len(unique_tags_3)
        beta = np.zeros((N, T))

        # Initialise — last position looks at END
        for s in range(N):
            beta[s, T-1] = A_5[tag_to_idx_5[unique_tags_3[s]], tag_to_idx_5[END_4]]

        # Recursion (right to left)
        for t in range(T-2, -1, -1):
            wt1 = word_to_idx_7.get(words[t+1], word_to_idx_7["<UNK>"])
            for s in range(N):
                beta[s, t] = sum(
                    A_5[tag_to_idx_5[unique_tags_3[s]], tag_to_idx_5[unique_tags_3[next_s]]]
                    * B_7[next_s, wt1]
                    * beta[next_s, t+1]
                    for next_s in range(N)
                )
        return beta

    print("backward_pass() defined")
    return (backward_pass,)


# ─────────────────────────────────────────────
# CELL 10 — Forward-Backward POS Tagger (from scratch)
# ─────────────────────────────────────────────
@app.cell
def _(backward_pass, forward_pass, known_vocab_3, np, unique_tags_3):
    def hmm_tag_sentence(sentence_tokens):
        """
        Input  : list of raw word strings
        Output : list of (word, tag) tuples

        For each position t, computes:
          posterior[s, t] = alpha[s,t] * beta[s,t]
        then normalises and picks argmax tag.
        """
        words = [
            w.lower() if w.lower() in known_vocab_3 else "<UNK>"
            for w in sentence_tokens
        ]

        alpha_10 = forward_pass(words)
        beta_10  = backward_pass(words)

        # Posterior: element-wise product, then normalise each column
        posterior_10 = alpha_10 * beta_10
        col_sums_10  = posterior_10.sum(axis=0, keepdims=True)
        col_sums_10  = np.where(col_sums_10 == 0, 1e-12, col_sums_10)
        posterior_10 = posterior_10 / col_sums_10

        # Pick best tag at each position
        best_tags_10 = [unique_tags_3[np.argmax(posterior_10[:, t])]
                        for t in range(len(words))]

        return list(zip(sentence_tokens, best_tags_10))

    # ── Test sentences
    test_sentences_10 = [
        "The cat sat on the mat",
        "The dog barks loudly",
        "She runs every morning",
        "Dogs are loyal animals",
        "The quick brown fox jumps",
    ]

    print("=" * 50)
    print("POS TAGGING — Forward-Backward (from scratch)")
    print("=" * 50)
    for sent_10 in test_sentences_10:
        result_10 = hmm_tag_sentence(sent_10.split())
        print(f"\n  Input  : {sent_10}")
        print(f"  Tagged : ", end="")
        print("  ".join(f"{w}/{t}" for w, t in result_10))
    print("\n" + "=" * 50)
    return hmm_tag_sentence, test_sentences_10


# ─────────────────────────────────────────────
# CELL 11 — POS Tagging WITH NLTK HMM
# ─────────────────────────────────────────────
@app.cell
def _(brown_sents_2, nltk, test_sentences_10):
    from nltk.tag import hmm as nltk_hmm_11

    trainer_11 = nltk_hmm_11.HiddenMarkovModelTrainer()
    hmm_11     = trainer_11.train_supervised(brown_sents_2)

    print("=" * 50)
    print("POS TAGGING — NLTK HiddenMarkovModelTagger")
    print("=" * 50)
    for sent_11 in test_sentences_10:
        tagged_11 = hmm_11.tag(sent_11.split())
        print(f"\n  Input  : {sent_11}")
        print(f"  Tagged : ", end="")
        print("  ".join(f"{w}/{t}" for w, t in tagged_11))
    print("\n" + "=" * 50)
    return hmm_11, nltk_hmm_11, tagged_11, trainer_11


# ─────────────────────────────────────────────
# CELL 12 — Manual Example (rendered)
# ─────────────────────────────────────────────
@app.cell
def _(mo,):
    mo.md("""
## Manual Solved Example — Forward-Backward Algorithm

### Toy Corpus

| # | Sentence |
|---|----------|
| 1 | The/DET  dog/N  barks/V |
| 2 | The/DET  cat/N  meows/V |

Tags: **DET, N, V** — Vocabulary: {the, dog, cat, barks, meows}

---

### Transition Matrix A  (add-1 smoothing)

|        |  DET  |   N   |   V   |  END  |
|--------|-------|-------|-------|-------|
| START  | 0.500 | 0.167 | 0.167 | 0.167 |
| DET    | 0.167 | 0.500 | 0.167 | 0.167 |
|  N     | 0.167 | 0.167 | 0.500 | 0.167 |
|  V     | 0.167 | 0.167 | 0.167 | 0.500 |

### Emission Matrix B  (add-1 smoothing)

|  Tag |  the  |  dog  |  cat  | barks | meows |
|------|-------|-------|-------|-------|-------|
| DET  | 0.429 | 0.143 | 0.143 | 0.143 | 0.143 |
|  N   | 0.143 | 0.286 | 0.286 | 0.143 | 0.143 |
|  V   | 0.143 | 0.143 | 0.143 | 0.286 | 0.286 |

---

## Input Sentence: "The dog barks"

---

## Step 1 — Forward Pass  α(s, t) = P(o_1..o_t, q_t = s)

### t = 1  (word = "the")

```
α(DET, 1) = P(DET|START) × P(the|DET) = 0.500 × 0.429 = 0.21450
α(N,   1) = P(N  |START) × P(the|N)   = 0.167 × 0.143 = 0.02388
α(V,   1) = P(V  |START) × P(the|V)   = 0.167 × 0.143 = 0.02388
```

### t = 2  (word = "dog")

```
α(DET, 2) = [α(DET,1)×P(DET|DET) + α(N,1)×P(DET|N) + α(V,1)×P(DET|V)] × P(dog|DET)
           = [0.21450×0.167       + 0.02388×0.167    + 0.02388×0.167   ] × 0.143
           = [0.03582             + 0.00399          + 0.00399          ] × 0.143
           = 0.04380 × 0.143 = 0.006263

α(N,   2) = [α(DET,1)×P(N|DET) + α(N,1)×P(N|N) + α(V,1)×P(N|V)] × P(dog|N)
           = [0.21450×0.500     + 0.02388×0.167  + 0.02388×0.167 ] × 0.286
           = [0.10725           + 0.00399        + 0.00399        ] × 0.286
           = 0.11523 × 0.286 = 0.032956

α(V,   2) = [α(DET,1)×P(V|DET) + α(N,1)×P(V|N) + α(V,1)×P(V|V)] × P(dog|V)
           = [0.21450×0.167     + 0.02388×0.500  + 0.02388×0.167 ] × 0.143
           = [0.03582           + 0.01194        + 0.00399        ] × 0.143
           = 0.05175 × 0.143 = 0.007400
```

### t = 3  (word = "barks")

```
α(DET, 3) = [α(DET,2)×0.167 + α(N,2)×0.167 + α(V,2)×0.167] × P(barks|DET)
           = [0.006263×0.167 + 0.032956×0.167 + 0.007400×0.167] × 0.143
           = [0.001046       + 0.005504       + 0.001236       ] × 0.143
           = 0.007786 × 0.143 = 0.001113

α(N,   3) = [α(DET,2)×0.167 + α(N,2)×0.167 + α(V,2)×0.167] × P(barks|N)
           = 0.007786 × 0.143 = 0.001113

α(V,   3) = [α(DET,2)×0.167 + α(N,2)×0.500 + α(V,2)×0.167] × P(barks|V)
           = [0.001046       + 0.016478      + 0.001236      ] × 0.286
           = 0.018760 × 0.286 = 0.005365
```

### Forward Table

| t  | Word  | α(DET)   | α(N)     | α(V)     |
|----|-------|----------|----------|----------|
| 1  | the   | 0.21450  | 0.02388  | 0.02388  |
| 2  | dog   | 0.006263 | 0.032956 | 0.007400 |
| 3  | barks | 0.001113 | 0.001113 | 0.005365 |

---

## Step 2 — Backward Pass  β(s, t) = P(o_{t+1}..o_T | q_t = s)

### t = 3  (last word — look at END)

```
β(DET, 3) = P(END|DET) = 0.167
β(N,   3) = P(END|N)   = 0.167
β(V,   3) = P(END|V)   = 0.500
```

### t = 2  (next word = "barks")

```
β(DET, 2) = P(DET|DET)×P(barks|DET)×β(DET,3) + P(N|DET)×P(barks|N)×β(N,3) + P(V|DET)×P(barks|V)×β(V,3)
           = 0.167×0.143×0.167 + 0.500×0.143×0.167 + 0.167×0.286×0.500
           = 0.003988          + 0.011945           + 0.023881
           = 0.039814

β(N,   2) = P(DET|N)×P(barks|DET)×β(DET,3) + P(N|N)×P(barks|N)×β(N,3) + P(V|N)×P(barks|V)×β(V,3)
           = 0.167×0.143×0.167 + 0.167×0.143×0.167 + 0.500×0.286×0.500
           = 0.003988          + 0.003988           + 0.071500
           = 0.079476

β(V,   2) = P(DET|V)×P(barks|DET)×β(DET,3) + P(N|V)×P(barks|N)×β(N,3) + P(V|V)×P(barks|V)×β(V,3)
           = 0.167×0.143×0.167 + 0.167×0.143×0.167 + 0.167×0.286×0.500
           = 0.003988          + 0.003988           + 0.023881
           = 0.031857
```

### t = 1  (next word = "dog")

```
β(DET, 1) = P(DET|DET)×P(dog|DET)×β(DET,2) + P(N|DET)×P(dog|N)×β(N,2) + P(V|DET)×P(dog|V)×β(V,2)
           = 0.167×0.143×0.039814 + 0.500×0.286×0.079476 + 0.167×0.143×0.031857
           = 0.000951             + 0.011365              + 0.000760
           = 0.013076

β(N,   1) = P(DET|N)×P(dog|DET)×β(DET,2) + P(N|N)×P(dog|N)×β(N,2) + P(V|N)×P(dog|V)×β(V,2)
           = 0.167×0.143×0.039814 + 0.167×0.286×0.079476 + 0.500×0.143×0.031857
           = 0.000951             + 0.003793              + 0.002278
           = 0.007022

β(V,   1) = P(DET|V)×P(dog|DET)×β(DET,2) + P(N|V)×P(dog|N)×β(N,2) + P(V|V)×P(dog|V)×β(V,2)
           = 0.167×0.143×0.039814 + 0.167×0.286×0.079476 + 0.167×0.143×0.031857
           = 0.000951             + 0.003793              + 0.000760
           = 0.005504
```

### Backward Table

| t  | Word  | β(DET)   | β(N)     | β(V)     |
|----|-------|----------|----------|----------|
| 1  | the   | 0.013076 | 0.007022 | 0.005504 |
| 2  | dog   | 0.039814 | 0.079476 | 0.031857 |
| 3  | barks | 0.167    | 0.167    | 0.500    |

---

## Step 3 — Posterior Probabilities  γ(s, t) = α(s,t) × β(s,t) / P(O)

```
γ(s, t) = α(s, t) × β(s, t)   then normalise each column to sum to 1
```

### Raw  α × β

| t  | Word  | α×β (DET)             | α×β (N)               | α×β (V)               |
|----|-------|-----------------------|-----------------------|-----------------------|
| 1  | the   | 0.21450 × 0.013076 = 0.002804 | 0.02388 × 0.007022 = 0.000168 | 0.02388 × 0.005504 = 0.000131 |
| 2  | dog   | 0.006263 × 0.039814 = 0.000249 | 0.032956 × 0.079476 = 0.002619 | 0.007400 × 0.031857 = 0.000236 |
| 3  | barks | 0.001113 × 0.167 = 0.000186 | 0.001113 × 0.167 = 0.000186 | 0.005365 × 0.500 = 0.002683 |

### Normalised  γ(s, t)  (divide each column by its sum)

**t = 1**  sum = 0.002804 + 0.000168 + 0.000131 = 0.003103
```
γ(DET, 1) = 0.002804 / 0.003103 = 0.9036
γ(N,   1) = 0.000168 / 0.003103 = 0.0542
γ(V,   1) = 0.000131 / 0.003103 = 0.0422
→ Best tag for "The" : DET  ✓
```

**t = 2**  sum = 0.000249 + 0.002619 + 0.000236 = 0.003104
```
γ(DET, 2) = 0.000249 / 0.003104 = 0.0802
γ(N,   2) = 0.002619 / 0.003104 = 0.8437
γ(V,   2) = 0.000236 / 0.003104 = 0.0761
→ Best tag for "dog" : N  ✓
```

**t = 3**  sum = 0.000186 + 0.000186 + 0.002683 = 0.003055
```
γ(DET, 3) = 0.000186 / 0.003055 = 0.0609
γ(N,   3) = 0.000186 / 0.003055 = 0.0609
γ(V,   3) = 0.002683 / 0.003055 = 0.8783
→ Best tag for "barks" : V  ✓
```

---

## Final Result

| Word  | DET    | N      | V      | Predicted Tag |
|-------|--------|--------|--------|---------------|
| The   | 0.9036 | 0.0542 | 0.0422 | **DET**       |
| dog   | 0.0802 | 0.8437 | 0.0761 | **N**         |
| barks | 0.0609 | 0.0609 | 0.8783 | **V**         |

**Tagged sentence:  The/DET   dog/N   barks/V**
""")
    return


# ─────────────────────────────────────────────
# CELL 13 — Verify manual example in code
# ─────────────────────────────────────────────
@app.cell
def _():
    import numpy as np_13

    toy_A_13 = {
        ("START","DET"):0.500,("START","N"):0.167,("START","V"):0.167,("START","END"):0.167,
        ("DET","DET"):0.167,  ("DET","N"):0.500,  ("DET","V"):0.167,  ("DET","END"):0.167,
        ("N","DET"):0.167,    ("N","N"):0.167,    ("N","V"):0.500,    ("N","END"):0.167,
        ("V","DET"):0.167,    ("V","N"):0.167,    ("V","V"):0.167,    ("V","END"):0.500,
    }
    toy_B_13 = {
        ("DET","the"):0.429,("DET","dog"):0.143,("DET","cat"):0.143,("DET","barks"):0.143,("DET","meows"):0.143,
        ("N","the"):0.143,  ("N","dog"):0.286,  ("N","cat"):0.286,  ("N","barks"):0.143,  ("N","meows"):0.143,
        ("V","the"):0.143,  ("V","dog"):0.143,  ("V","cat"):0.143,  ("V","barks"):0.286,  ("V","meows"):0.286,
    }
    tags_13 = ["DET", "N", "V"]

    def fb_toy(sentence_str):
        words = sentence_str.lower().split()
        T, N13 = len(words), len(tags_13)

        # Forward
        alpha_13 = np_13.zeros((N13, T))
        for s_13, tg_13 in enumerate(tags_13):
            alpha_13[s_13, 0] = (toy_A_13.get(("START", tg_13), 1e-9)
                                  * toy_B_13.get((tg_13, words[0]), 1e-9))
        for t_13 in range(1, T):
            for s_13, tg_13 in enumerate(tags_13):
                alpha_13[s_13, t_13] = (
                    sum(alpha_13[ps_13, t_13-1]
                        * toy_A_13.get((tags_13[ps_13], tg_13), 1e-9)
                        for ps_13 in range(N13))
                    * toy_B_13.get((tg_13, words[t_13]), 1e-9)
                )

        # Backward
        beta_13 = np_13.zeros((N13, T))
        for s_13, tg_13 in enumerate(tags_13):
            beta_13[s_13, T-1] = toy_A_13.get((tg_13, "END"), 1e-9)
        for t_13 in range(T-2, -1, -1):
            for s_13, tg_13 in enumerate(tags_13):
                beta_13[s_13, t_13] = sum(
                    toy_A_13.get((tg_13, tags_13[ns_13]), 1e-9)
                    * toy_B_13.get((tags_13[ns_13], words[t_13+1]), 1e-9)
                    * beta_13[ns_13, t_13+1]
                    for ns_13 in range(N13)
                )

        # Posterior
        gamma_13  = alpha_13 * beta_13
        col_sum_13 = gamma_13.sum(axis=0, keepdims=True)
        col_sum_13 = np_13.where(col_sum_13 == 0, 1e-12, col_sum_13)
        gamma_13   = gamma_13 / col_sum_13

        print(f"\nSentence: '{sentence_str}'")
        print(f"{'Word':8s}  {'DET':8s}  {'N':8s}  {'V':8s}  {'Tag':5s}")
        print("-" * 46)
        result_13 = []
        for t_13, w_13 in enumerate(sentence_str.split()):
            probs_13 = gamma_13[:, t_13]
            best_13  = tags_13[int(np_13.argmax(probs_13))]
            print(f"{w_13:8s}  {probs_13[0]:.4f}    {probs_13[1]:.4f}    {probs_13[2]:.4f}    {best_13}")
            result_13.append((w_13, best_13))
        print("\nTagged:", "  ".join(f"{w}/{t}" for w, t in result_13))
        return result_13

    fb_toy("The dog barks")
    fb_toy("The cat meows")
    return fb_toy, np_13, tags_13, toy_A_13, toy_B_13


if __name__ == "__main__":
    app.run()