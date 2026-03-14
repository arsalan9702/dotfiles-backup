import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("""
    # HMM Part-of-Speech Tagger — Forward Algorithm
    ### Brown Corpus | Transition Matrix | Emission Matrix | Grammar Check
    Using the **Forward Algorithm** to compute sentence probability P(O) and
    determine whether a sentence is grammatically valid.
    """)
    return (mo,)


# ─────────────────────────────────────────────
# CELL 1 — Imports
# ─────────────────────────────────────────────
@app.cell
def _():
    import nltk
    import numpy as np
    from collections import defaultdict, Counter
    import math

    nltk.download("brown",            quiet=True)
    nltk.download("universal_tagset", quiet=True)
    nltk.download("punkt",            quiet=True)

    print("Imports OK")
    return Counter, defaultdict, math, nltk, np


# ─────────────────────────────────────────────
# CELL 2 — Load Brown Corpus
# ─────────────────────────────────────────────
@app.cell
def _(nltk):
    from nltk.corpus import brown

    brown_tagged_sents_2 = brown.tagged_sents(tagset="universal")
    brown_tagged_words_2 = brown.tagged_words(tagset="universal")

    print(f"Total sentences : {len(brown_tagged_sents_2)}")
    print(f"Total words     : {len(brown_tagged_words_2)}")
    print(f"Sample          : {brown_tagged_sents_2[0][:5]}")
    return brown, brown_tagged_sents_2, brown_tagged_words_2


# ─────────────────────────────────────────────
# CELL 3 — Vocabulary and Tag Set
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_tagged_words_2):
    all_tags_3  = [tag  for _, tag  in brown_tagged_words_2]
    all_words_3 = [word for word, _ in brown_tagged_words_2]

    unique_tags_3 = sorted(set(all_tags_3))
    vocab_counts_3 = Counter(all_words_3)

    FREQ_THRESH = 2
    known_vocab_3 = {w for w, c in vocab_counts_3.items() if c >= FREQ_THRESH}

    print(f"Unique POS tags : {len(unique_tags_3)}  →  {unique_tags_3}")
    print(f"Vocabulary size : {len(known_vocab_3)}")
    return (
        FREQ_THRESH,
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
def _(Counter, brown_tagged_sents_2):
    START_4 = "<START>"
    END_4   = "<END>"

    trans_counts_4   = Counter()
    tag_unigrams_4   = Counter()

    for sent_4 in brown_tagged_sents_2:
        prev_4 = START_4
        tag_unigrams_4[START_4] += 1
        for _, tag_4 in sent_4:
            trans_counts_4[(prev_4, tag_4)] += 1
            tag_unigrams_4[tag_4] += 1
            prev_4 = tag_4
        trans_counts_4[(prev_4, END_4)] += 1

    print("Transition counts built.")
    print(f"  NOUN → VERB : {trans_counts_4[('NOUN','VERB')]}")
    print(f"  DET  → NOUN : {trans_counts_4[('DET','NOUN')]}")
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

    # ── pretty-print 12×12 (real tags only, no START/END rows/cols)
    inner_idx_5 = [tag_to_idx_5[t] for t in unique_tags_3]
    A_12_5      = A_5[np.ix_(inner_idx_5, inner_idx_5)]

    cw = 7
    hdr = f"{'':10s}" + "".join(f"{t:>{cw}}" for t in unique_tags_3)
    print("Transition Matrix A  (12×12,  P(col | row)):\n")
    print(hdr)
    print("-" * len(hdr))
    for i_5, rt_5 in enumerate(unique_tags_3):
        row_5 = f"{rt_5:10s}" + "".join(f"{A_12_5[i_5,j_5]:>{cw}.4f}" for j_5 in range(12))
        print(row_5)

    print(f"\nP(VERB | NOUN)  = {A_5[tag_to_idx_5['NOUN'], tag_to_idx_5['VERB']]:.4f}")
    print(f"P(NOUN | DET)   = {A_5[tag_to_idx_5['DET'],  tag_to_idx_5['NOUN']]:.4f}")
    return (
        A_12_5,
        A_5,
        A_raw_5,
        A_smooth_5,
        all_tags_ext_5,
        cw,
        hdr,
        inner_idx_5,
        n_ext_5,
        tag_to_idx_5,
    )


# ─────────────────────────────────────────────
# CELL 6 — Emission Counts
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_tagged_words_2, known_vocab_3):
    emission_counts_6 = Counter()
    tag_word_total_6  = Counter()

    for word_6, tag_6 in brown_tagged_words_2:
        surf_6 = word_6.lower() if word_6.lower() in known_vocab_3 else "<UNK>"
        emission_counts_6[(tag_6, surf_6)] += 1
        tag_word_total_6[tag_6] += 1

    print("Emission counts built.")
    print(f"  (NOUN, 'time') : {emission_counts_6[('NOUN','time')]}")
    print(f"  (VERB, 'runs') : {emission_counts_6[('VERB','runs')]}")
    return emission_counts_6, tag_word_total_6


# ─────────────────────────────────────────────
# CELL 7 — Emission Matrix B  (add-1 smoothing)
# ─────────────────────────────────────────────
@app.cell
def _(
    Counter,
    emission_counts_6,
    known_vocab_3,
    np,
    tag_to_idx_5,
    unique_tags_3,
):
    all_obs_7   = sorted(known_vocab_3 | {"<UNK>"})
    word_to_idx_7 = {w: i for i, w in enumerate(all_obs_7)}
    n_obs_7     = len(all_obs_7)
    n_states_7  = len(unique_tags_3)

    def _build_B():
        B_r = np.zeros((n_states_7, n_obs_7))
        for (tag_b, word_b), cnt_b in emission_counts_6.items():
            if tag_b in tag_to_idx_5 and word_b in word_to_idx_7:
                B_r[unique_tags_3.index(tag_b), word_to_idx_7[word_b]] = cnt_b
        B_s = B_r + 1.0
        return B_s / B_s.sum(axis=1, keepdims=True)

    B_7 = _build_B()

    print(f"Emission Matrix shape : {B_7.shape}")
    print(f"P('time'  | NOUN) = {B_7[unique_tags_3.index('NOUN'), word_to_idx_7.get('time',0)]:.6f}")
    print(f"P('runs'  | VERB) = {B_7[unique_tags_3.index('VERB'), word_to_idx_7.get('runs',0)]:.6f}")

    # ── pretty-print 12×12: best non-punct word per tag as columns
    punct_set_7 = {",",".",";","?","!","--","(",")",":","''","``","<UNK>"}
    top_cols_7  = []
    for tg_7 in unique_tags_3:
        ri_7 = unique_tags_3.index(tg_7)
        fi_7 = [i for i in np.argsort(B_7[ri_7])[::-1]
                if all_obs_7[i] not in punct_set_7]
        top_cols_7.append(all_obs_7[fi_7[0]])

    cw_7 = 12
    hdr_7 = f"{'TAG':8s}" + "".join(f"{w:>{cw_7}}" for w in top_cols_7)
    print("\nEmission Matrix B  (12 tags × 12 top words,  P(word | tag)):\n")
    print(hdr_7)
    print("-" * len(hdr_7))
    for tg_7 in unique_tags_3:
        ri_7   = unique_tags_3.index(tg_7)
        row_7  = f"{tg_7:8s}" + "".join(
            f"{B_7[ri_7, word_to_idx_7.get(w, word_to_idx_7['<UNK>'])]:>{cw_7}.5f}"
            for w in top_cols_7
        )
        print(row_7)
    return (
        B_7,
        all_obs_7,
        cw_7,
        hdr_7,
        n_obs_7,
        n_states_7,
        punct_set_7,
        top_cols_7,
        word_to_idx_7,
    )


# ─────────────────────────────────────────────
# CELL 8 — Forward Algorithm (from scratch)
# ─────────────────────────────────────────────
@app.cell
def _(
    A_5,
    B_7,
    END_4,
    START_4,
    all_obs_7,
    known_vocab_3,
    math,
    np,
    tag_to_idx_5,
    unique_tags_3,
    word_to_idx_7,
):
    def forward_algorithm(sentence_tokens):
        """
        Compute log P(O) = log of total probability of the observed word sequence
        summed over ALL possible tag sequences.

        Returns: log probability (float)
        """
        words = [
            w.lower() if w.lower() in known_vocab_3 else "<UNK>"
            for w in sentence_tokens
        ]
        T = len(words)
        N = len(unique_tags_3)

        # alpha[s][t] = P(o_1, o_2, ..., o_t, q_t = s)
        # Work in log space to avoid underflow
        log_alpha = np.full((N, T), -np.inf)

        start_idx_f = tag_to_idx_5[START_4]

        # ── Initialise  (t = 0)
        w0_idx = word_to_idx_7.get(words[0], word_to_idx_7["<UNK>"])
        for s in range(N):
            s_ext = tag_to_idx_5[unique_tags_3[s]]
            log_a = math.log(A_5[start_idx_f, s_ext] + 1e-12)
            log_b = math.log(B_7[s, w0_idx]          + 1e-12)
            log_alpha[s, 0] = log_a + log_b

        # ── Recursion
        for t in range(1, T):
            wt_idx = word_to_idx_7.get(words[t], word_to_idx_7["<UNK>"])
            for s in range(N):
                s_ext = tag_to_idx_5[unique_tags_3[s]]
                log_b = math.log(B_7[s, wt_idx] + 1e-12)
                # log-sum-exp over all previous states
                log_trans = np.array([
                    log_alpha[prev_s, t-1]
                    + math.log(A_5[tag_to_idx_5[unique_tags_3[prev_s]], s_ext] + 1e-12)
                    for prev_s in range(N)
                ])
                # numerically stable log-sum-exp
                max_val = np.max(log_trans)
                log_alpha[s, t] = max_val + math.log(np.sum(np.exp(log_trans - max_val))) + log_b

        # ── Termination: sum over all final states → END
        end_idx_f = tag_to_idx_5[END_4]
        log_final = np.array([
            log_alpha[s, T-1]
            + math.log(A_5[tag_to_idx_5[unique_tags_3[s]], end_idx_f] + 1e-12)
            for s in range(N)
        ])
        max_f  = np.max(log_final)
        log_px = max_f + math.log(np.sum(np.exp(log_final - max_f)))

        return float(log_px)

    print("forward_algorithm() defined")
    return (forward_algorithm,)


# ─────────────────────────────────────────────
# CELL 9 — Grammar Check WITHOUT NLTK
# ─────────────────────────────────────────────
@app.cell
def _(forward_algorithm):
    pairs_9 = [
        ("The cat sat on the mat",   "Cat the sat mat the on"),
        ("The dog barks loudly",     "Barks dog the loudly"),
        ("She runs every morning",   "Morning every runs she"),
    ]

    print("=" * 60)
    print("GRAMMAR CHECK — Forward Algorithm (from scratch)")
    print("=" * 60)

    for correct_9, wrong_9 in pairs_9:
        lp_c9 = forward_algorithm(correct_9.split())
        lp_w9 = forward_algorithm(wrong_9.split())
        verdict_9 = "PASS" if lp_c9 > lp_w9 else "FAIL"
        print(f"\n  Correct  : '{correct_9}'")
        print(f"  Wrong    : '{wrong_9}'")
        print(f"  log P(correct)  = {lp_c9:.4f}")
        print(f"  log P(wrong)    = {lp_w9:.4f}")
        print(f"  Grammar check   : {verdict_9}")

    print("\n" + "=" * 60)
    return lp_c9, lp_w9, pairs_9, verdict_9


# ─────────────────────────────────────────────
# CELL 10 — Grammar Check WITH NLTK HMM
# ─────────────────────────────────────────────
@app.cell
def _(brown_tagged_sents_2, math, nltk):
    from nltk.tag import hmm as nltk_hmm_10

    trainer_10 = nltk_hmm_10.HiddenMarkovModelTrainer()
    hmm_10     = trainer_10.train_supervised(brown_tagged_sents_2[:40000])

    pairs_10 = [
        ("The cat sat on the mat".split(),   "Cat the sat mat the on".split()),
        ("The dog barks loudly".split(),     "Barks dog the loudly".split()),
        ("She runs every morning".split(),   "Morning every runs she".split()),
    ]

    print("=" * 60)
    print("GRAMMAR CHECK — NLTK HiddenMarkovModelTagger")
    print("=" * 60)

    for c_10, w_10 in pairs_10:
        lp_c10 = math.log(hmm_10.probability(hmm_10.tag(c_10)) + 1e-300)
        lp_w10 = math.log(hmm_10.probability(hmm_10.tag(w_10)) + 1e-300)
        verd10 = "PASS" if lp_c10 > lp_w10 else "FAIL"
        print(f"\n  Correct  : {' '.join(c_10)}")
        print(f"  Wrong    : {' '.join(w_10)}")
        print(f"  log P(correct)  = {lp_c10:.4f}")
        print(f"  log P(wrong)    = {lp_w10:.4f}")
        print(f"  Grammar check   : {verd10}")

    print("\n" + "=" * 60)
    return (
        hmm_10,
        lp_c10,
        lp_w10,
        nltk_hmm_10,
        pairs_10,
        trainer_10,
        verd10,
    )


# ─────────────────────────────────────────────
# CELL 11 — Manual Example (rendered)
# ─────────────────────────────────────────────
@app.cell
def _(mo,):
    mo.md("""
## Manual Solved Example — Forward Algorithm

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

## Forward Algorithm on "The dog barks"

The Forward algorithm computes:

> **P(O) = P(the, dog, barks) = sum over ALL tag sequences of P(O, tag_seq)**

This is different from Viterbi which finds only the single best path.
Here we sum contributions from every possible path.

---

### Initialise  α(s, 1)  for word "the"

```
α(DET, 1) = P(DET|START) × P(the|DET) = 0.500 × 0.429 = 0.2145
α(N,   1) = P(N  |START) × P(the|N)   = 0.167 × 0.143 = 0.0239
α(V,   1) = P(V  |START) × P(the|V)   = 0.167 × 0.143 = 0.0239
```

| State | α(s, 1) |
|-------|---------|
| DET   | 0.2145  |
| N     | 0.0239  |
| V     | 0.0239  |

---

### Recursion  α(s, 2)  for word "dog"

Formula:  α(s, t) = [ Σ_{s'} α(s', t-1) × A(s'→s) ] × B(s, word_t)

**α(DET, 2):**
```
= [ α(DET,1)×P(DET|DET) + α(N,1)×P(DET|N) + α(V,1)×P(DET|V) ] × P(dog|DET)
= [ 0.2145×0.167        + 0.0239×0.167      + 0.0239×0.167    ] × 0.143
= [ 0.03582             + 0.00399           + 0.00399          ] × 0.143
= 0.04380 × 0.143
= 0.006263
```

**α(N, 2):**
```
= [ α(DET,1)×P(N|DET) + α(N,1)×P(N|N) + α(V,1)×P(N|V) ] × P(dog|N)
= [ 0.2145×0.500      + 0.0239×0.167   + 0.0239×0.167  ] × 0.286
= [ 0.10725           + 0.00399        + 0.00399        ] × 0.286
= 0.11523 × 0.286
= 0.032956
```

**α(V, 2):**
```
= [ α(DET,1)×P(V|DET) + α(N,1)×P(V|N) + α(V,1)×P(V|V) ] × P(dog|V)
= [ 0.2145×0.167      + 0.0239×0.500   + 0.0239×0.167  ] × 0.143
= [ 0.03582           + 0.01195        + 0.00399        ] × 0.143
= 0.05176 × 0.143
= 0.007402
```

| State | α(s, 2)  |
|-------|----------|
| DET   | 0.006263 |
| N     | 0.032956 |
| V     | 0.007402 |

---

### Recursion  α(s, 3)  for word "barks"

**α(DET, 3):**
```
= [ 0.006263×0.167 + 0.032956×0.167 + 0.007402×0.167 ] × P(barks|DET)
= [ 0.001046       + 0.005504       + 0.001236        ] × 0.143
= 0.007786 × 0.143
= 0.001113
```

**α(N, 3):**
```
= [ 0.006263×0.167 + 0.032956×0.167 + 0.007402×0.167 ] × P(barks|N)
= 0.007786 × 0.143
= 0.001113
```

**α(V, 3):**
```
= [ 0.006263×0.167 + 0.032956×0.500 + 0.007402×0.167 ] × P(barks|V)
= [ 0.001046       + 0.016478       + 0.001236        ] × 0.286
= 0.018760 × 0.286
= 0.005365
```

| State | α(s, 3)  |
|-------|----------|
| DET   | 0.001113 |
| N     | 0.001113 |
| V     | 0.005365 |

---

### Termination — P("The dog barks")

```
P(O) = Σ_s  α(s, T) × P(END | s)

     = α(DET,3)×P(END|DET) + α(N,3)×P(END|N) + α(V,3)×P(END|V)
     = 0.001113 × 0.167    + 0.001113 × 0.167  + 0.005365 × 0.500
     = 0.000186            + 0.000186           + 0.002683
     = 0.003055

log P("The dog barks") = log(0.003055) = -5.790
```

---

## Grammar Check — "The dog barks" vs "barks dog The"

### "barks dog The"  →  Forward gives P(O)

Running the same forward pass on "barks dog The":

```
α(DET,1) = P(DET|START)×P(barks|DET) = 0.500×0.143 = 0.0715
α(N,  1) = P(N|START)  ×P(barks|N)   = 0.167×0.143 = 0.0239
α(V,  1) = P(V|START)  ×P(barks|V)   = 0.167×0.286 = 0.0478
```

```
α(DET,2): [0.0715×0.167 + 0.0239×0.167 + 0.0478×0.167] × P(dog|DET)
         = [0.01944]     × 0.143 = 0.002780

α(N,  2): [0.0715×0.167 + 0.0239×0.500 + 0.0478×0.167] × P(dog|N)
         = [0.03131]     × 0.286 = 0.008955

α(V,  2): [0.0715×0.167 + 0.0239×0.167 + 0.0478×0.167] × P(dog|V)
         = [0.01944]     × 0.143 = 0.002780
```

```
α(DET,3): [0.002780×0.167 + 0.008955×0.167 + 0.002780×0.167] × P(the|DET)
         = [0.002418]      × 0.429 = 0.001037

α(N,  3): [0.002780×0.167 + 0.008955×0.167 + 0.002780×0.167] × P(the|N)
         = [0.002418]      × 0.143 = 0.000346

α(V,  3): [0.002780×0.167 + 0.008955×0.500 + 0.002780×0.167] × P(the|V)
         = [0.005394]      × 0.143 = 0.000771
```

```
P("barks dog The") = 0.001037×0.167 + 0.000346×0.167 + 0.000771×0.500
                   = 0.000173       + 0.000058        + 0.000386
                   = 0.000617

log P("barks dog The") = log(0.000617) = -7.389
```

---

### Final Comparison

| Sentence        | P(O)    | log P(O)  |
|-----------------|---------|-----------|
| The dog barks   | 0.003055 | **-5.790** |
| barks dog The   | 0.000617 |   -7.389  |

Since **-5.790 > -7.389**, the HMM assigns higher probability to
**"The dog barks"** — correctly identifying it as the grammatical sentence.

The key insight of the Forward Algorithm: it considers ALL possible tag sequences
(not just the best one like Viterbi), giving a true total probability of the
observed word sequence under the HMM.
""")
    return


# ─────────────────────────────────────────────
# CELL 12 — Verify manual example in code
# ─────────────────────────────────────────────
@app.cell
def _(math,):
    toy_A_12 = {
        ("START","DET"): 0.500, ("START","N"): 0.167, ("START","V"): 0.167, ("START","END"): 0.167,
        ("DET","DET"):   0.167, ("DET","N"):   0.500, ("DET","V"):   0.167, ("DET","END"):   0.167,
        ("N","DET"):     0.167, ("N","N"):     0.167, ("N","V"):     0.500, ("N","END"):     0.167,
        ("V","DET"):     0.167, ("V","N"):     0.167, ("V","V"):     0.167, ("V","END"):     0.500,
    }

    toy_B_12 = {
        ("DET","the"):0.429, ("DET","dog"):0.143, ("DET","cat"):0.143,
        ("DET","barks"):0.143, ("DET","meows"):0.143,
        ("N","the"):0.143, ("N","dog"):0.286, ("N","cat"):0.286,
        ("N","barks"):0.143, ("N","meows"):0.143,
        ("V","the"):0.143, ("V","dog"):0.143, ("V","cat"):0.143,
        ("V","barks"):0.286, ("V","meows"):0.286,
    }

    toy_tags_12 = ["DET", "N", "V"]

    def forward_toy(sentence_str):
        words = sentence_str.lower().split()
        T = len(words)
        N = len(toy_tags_12)

        alpha = [[0.0]*N for _ in range(T)]

        # Init
        for s, tag in enumerate(toy_tags_12):
            alpha[0][s] = (toy_A_12.get(("START", tag), 1e-9)
                           * toy_B_12.get((tag, words[0]), 1e-9))

        # Recursion
        for t in range(1, T):
            for s, tag in enumerate(toy_tags_12):
                alpha[t][s] = (
                    sum(alpha[t-1][prev_s]
                        * toy_A_12.get((toy_tags_12[prev_s], tag), 1e-9)
                        for prev_s in range(N))
                    * toy_B_12.get((tag, words[t]), 1e-9)
                )

        # Termination
        prob = sum(alpha[T-1][s] * toy_A_12.get((toy_tags_12[s], "END"), 1e-9)
                   for s in range(N))
        return prob

    p_correct_12   = forward_toy("The dog barks")
    p_incorrect_12 = forward_toy("barks dog The")

    print(f"P('The dog barks')  = {p_correct_12:.6f}   log = {math.log(p_correct_12):.4f}")
    print(f"P('barks dog The')  = {p_incorrect_12:.6f}  log = {math.log(p_incorrect_12):.4f}")
    print()
    if p_correct_12 > p_incorrect_12:
        print("Grammar check PASSED: 'The dog barks' has higher probability.")
    else:
        print("Grammar check FAILED.")
    return (
        forward_toy,
        math,
        p_correct_12,
        p_incorrect_12,
        toy_A_12,
        toy_B_12,
        toy_tags_12,
    )


if __name__ == "__main__":
    app.run()