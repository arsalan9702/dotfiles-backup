import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("# HMM Part-of-Speech Tagger\n### Using Brown Corpus — With and Without NLTK")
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

    nltk.download("brown",          quiet=True)
    nltk.download("universal_tagset", quiet=True)
    nltk.download("punkt",          quiet=True)

    print("Imports OK")
    return Counter, defaultdict, math, nltk, np


# ─────────────────────────────────────────────
# CELL 2 — Load Brown corpus
# ─────────────────────────────────────────────
@app.cell
def _(nltk):
    from nltk.corpus import brown

    brown_tagged_sents = brown.tagged_sents(tagset="universal")
    brown_tagged_words = brown.tagged_words(tagset="universal")

    print(f"Total sentences : {len(brown_tagged_sents)}")
    print(f"Total words     : {len(brown_tagged_words)}")
    print(f"Sample sentence : {brown_tagged_sents[0][:6]}")
    return brown, brown_tagged_sents, brown_tagged_words


# ─────────────────────────────────────────────
# CELL 3 — Build vocabulary and tag set
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_tagged_sents, brown_tagged_words):
    all_tags_list   = [tag  for _, tag  in brown_tagged_words]
    all_words_list  = [word for word, _ in brown_tagged_words]

    unique_tags  = sorted(set(all_tags_list))
    vocab_counts = Counter(all_words_list)

    # Keep only words that appear >= 2 times; everything else → "<UNK>"
    FREQ_THRESHOLD = 2
    known_vocab = {w for w, c in vocab_counts.items() if c >= FREQ_THRESHOLD}

    print(f"Unique POS tags : {len(unique_tags)}  → {unique_tags}")
    print(f"Vocabulary size : {len(known_vocab)}")
    return (
        FREQ_THRESHOLD,
        all_tags_list,
        all_words_list,
        known_vocab,
        unique_tags,
        vocab_counts,
    )


# ─────────────────────────────────────────────
# CELL 4 — Count transitions  P(tag_j | tag_i)
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_tagged_sents, unique_tags):
    START_TAG = "<START>"
    END_TAG   = "<END>"

    transition_counts = Counter()
    tag_unigram_counts = Counter()

    for sent_4 in brown_tagged_sents:
        prev_tag = START_TAG
        tag_unigram_counts[START_TAG] += 1
        for _, tag_4 in sent_4:
            transition_counts[(prev_tag, tag_4)] += 1
            tag_unigram_counts[tag_4] += 1
            prev_tag = tag_4
        transition_counts[(prev_tag, END_TAG)] += 1

    print("Transition count sample (NOUN → VERB):",
          transition_counts[("NOUN", "VERB")])
    print("Tag unigram count sample  NOUN :",
          tag_unigram_counts["NOUN"])
    return (
        END_TAG,
        START_TAG,
        tag_unigram_counts,
        transition_counts,
    )


# ─────────────────────────────────────────────
# CELL 5 — Build TRANSITION MATRIX  (add-1 smoothing)
# ─────────────────────────────────────────────
@app.cell
def _(
    END_TAG,
    START_TAG,
    np,
    tag_unigram_counts,
    transition_counts,
    unique_tags,
):
    # Rows = from-tag, Cols = to-tag  (include START and END)
    all_tags_ext = [START_TAG] + unique_tags + [END_TAG]
    n_tags_ext   = len(all_tags_ext)
    tag_to_idx   = {t: i for i, t in enumerate(all_tags_ext)}

    A_raw = np.zeros((n_tags_ext, n_tags_ext))

    for (t_from, t_to), cnt in transition_counts.items():
        r = tag_to_idx[t_from]
        c = tag_to_idx[t_to]
        A_raw[r, c] = cnt

    # Add-1 (Laplace) smoothing then normalise rows
    A_smooth = A_raw + 1.0
    A_matrix = A_smooth / A_smooth.sum(axis=1, keepdims=True)

    print("Transition Matrix shape:", A_matrix.shape)
    print(f"P(VERB | NOUN)   = {A_matrix[tag_to_idx['NOUN'],   tag_to_idx['VERB']]:.4f}")
    print(f"P(DET  | START)  = {A_matrix[tag_to_idx[START_TAG],tag_to_idx['DET']]:.4f}")
    return (
        A_matrix,
        A_raw,
        A_smooth,
        all_tags_ext,
        n_tags_ext,
        tag_to_idx,
    )


# ─────────────────────────────────────────────
# CELL 6 — Count emissions  P(word | tag)
# ─────────────────────────────────────────────
@app.cell
def _(Counter, brown_tagged_words, known_vocab):
    emission_counts = Counter()
    tag_word_total  = Counter()

    for word_6, tag_6 in brown_tagged_words:
        surface = word_6.lower() if word_6.lower() in known_vocab else "<UNK>"
        emission_counts[(tag_6, surface)] += 1
        tag_word_total[tag_6] += 1

    print("Emission count sample  (NOUN, 'time') :",
          emission_counts[("NOUN", "time")])
    print("Total words tagged as NOUN            :",
          tag_word_total["NOUN"])
    return emission_counts, tag_word_total


# ─────────────────────────────────────────────
# CELL 7 — Build EMISSION MATRIX  (add-1 smoothing)
# ─────────────────────────────────────────────
@app.cell
def _(
    Counter,
    brown_tagged_words,
    emission_counts,
    known_vocab,
    np,
    tag_to_idx,
    tag_word_total,
    unique_tags,
):
    all_obs_vocab = sorted(known_vocab | {"<UNK>"})
    word_to_idx   = {w: i for i, w in enumerate(all_obs_vocab)}
    n_obs         = len(all_obs_vocab)
    n_states      = len(unique_tags)

    B_raw = np.zeros((n_states, n_obs))

    for (tag_7, word_7), cnt in emission_counts.items():
        if tag_7 in tag_to_idx and word_7 in word_to_idx:
            r = unique_tags.index(tag_7)
            c = word_to_idx[word_7]
            B_raw[r, c] = cnt

    # Add-1 smoothing
    B_smooth = B_raw + 1.0
    B_matrix = B_smooth / B_smooth.sum(axis=1, keepdims=True)

    print("Emission Matrix shape :", B_matrix.shape)
    print(f"P('time'  | NOUN) = {B_matrix[unique_tags.index('NOUN'), word_to_idx.get('time',0)]:.6f}")
    print(f"P('runs'  | VERB) = {B_matrix[unique_tags.index('VERB'), word_to_idx.get('runs',0)]:.6f}")
    return (
        B_matrix,
        B_raw,
        B_smooth,
        all_obs_vocab,
        n_obs,
        n_states,
        word_to_idx,
    )


# ─────────────────────────────────────────────
# CELL 8 — Viterbi algorithm (from scratch — no NLTK)
# ─────────────────────────────────────────────
@app.cell
def _(
    A_matrix,
    B_matrix,
    END_TAG,
    START_TAG,
    known_vocab,
    math,
    np,
    tag_to_idx,
    unique_tags,
    word_to_idx,
):
    def viterbi_scratch(sentence_tokens):
        """
        sentence_tokens : list of raw word strings
        Returns         : list of (word, predicted_tag) tuples
        """
        words = [w.lower() if w.lower() in known_vocab else "<UNK>"
                 for w in sentence_tokens]
        T  = len(words)
        N  = len(unique_tags)  # number of real tags (no START/END)

        # log-prob matrices
        viterbi = np.full((N, T), -np.inf)
        backptr = np.zeros((N, T), dtype=int)

        start_idx = tag_to_idx[START_TAG]

        # ── Initialise (t=0)
        for s in range(N):
            tag_s   = unique_tags[s]
            s_ext   = tag_to_idx[tag_s]
            w_idx   = word_to_idx.get(words[0], word_to_idx["<UNK>"])
            log_a   = math.log(A_matrix[start_idx, s_ext] + 1e-12)
            log_b   = math.log(B_matrix[s, w_idx]         + 1e-12)
            viterbi[s, 0] = log_a + log_b

        # ── Recursion
        for t in range(1, T):
            w_idx = word_to_idx.get(words[t], word_to_idx["<UNK>"])
            for s in range(N):
                tag_s = unique_tags[s]
                s_ext = tag_to_idx[tag_s]
                log_b = math.log(B_matrix[s, w_idx] + 1e-12)
                scores = np.array([
                    viterbi[prev_s, t-1]
                    + math.log(A_matrix[tag_to_idx[unique_tags[prev_s]], s_ext] + 1e-12)
                    for prev_s in range(N)
                ])
                best_prev       = int(np.argmax(scores))
                viterbi[s, t]   = scores[best_prev] + log_b
                backptr[s, t]   = best_prev

        # ── Termination (→ END)
        end_idx   = tag_to_idx[END_TAG]
        final_scores = np.array([
            viterbi[s, T-1]
            + math.log(A_matrix[tag_to_idx[unique_tags[s]], end_idx] + 1e-12)
            for s in range(N)
        ])
        best_last = int(np.argmax(final_scores))

        # ── Backtrack
        path = [best_last]
        for t in range(T-1, 0, -1):
            path.insert(0, backptr[path[0], t])

        return list(zip(sentence_tokens, [unique_tags[s] for s in path]))

    print("viterbi_scratch() defined")
    return (viterbi_scratch,)


# ─────────────────────────────────────────────
# CELL 9 — Tag sentences WITHOUT library
# ─────────────────────────────────────────────
@app.cell
def _(viterbi_scratch):
    correct_sentence_raw   = "The cat sat on the mat"
    incorrect_sentence_raw = "Cat the sat mat the on"

    tokens_correct   = correct_sentence_raw.split()
    tokens_incorrect = incorrect_sentence_raw.split()

    tags_correct   = viterbi_scratch(tokens_correct)
    tags_incorrect = viterbi_scratch(tokens_incorrect)

    print("=== CORRECT SENTENCE ===")
    for w9, t9 in tags_correct:
        print(f"  {w9:15s} → {t9}")

    print("\n=== INCORRECT/SCRAMBLED SENTENCE ===")
    for w9, t9 in tags_incorrect:
        print(f"  {w9:15s} → {t9}")
    return (
        correct_sentence_raw,
        incorrect_sentence_raw,
        tags_correct,
        tags_incorrect,
        tokens_correct,
        tokens_incorrect,
    )


# ─────────────────────────────────────────────
# CELL 10 — Grammaticality check (from scratch)
# ─────────────────────────────────────────────
@app.cell
def _(
    A_matrix,
    END_TAG,
    START_TAG,
    math,
    tag_to_idx,
    tags_correct,
    tags_incorrect,
    unique_tags,
):
    def sentence_log_prob(tagged_tokens):
        """
        Compute log P(sentence) = sum of log P(tag_i | tag_{i-1}) + log P(word | tag_i)
        using only the transition probabilities (tag-sequence likelihood).
        A grammatically ordered sentence should have a higher probability.
        """
        prev = START_TAG
        lp   = 0.0
        for _, tag in tagged_tokens:
            lp  += math.log(A_matrix[tag_to_idx[prev], tag_to_idx[tag]] + 1e-12)
            prev = tag
        lp += math.log(A_matrix[tag_to_idx[prev], tag_to_idx[END_TAG]] + 1e-12)
        return lp

    lp_correct   = sentence_log_prob(tags_correct)
    lp_incorrect = sentence_log_prob(tags_incorrect)

    print(f"Log P(correct sentence)   = {lp_correct:.4f}")
    print(f"Log P(incorrect sentence) = {lp_incorrect:.4f}")
    print()
    if lp_correct > lp_incorrect:
        print("Result: the CORRECT sentence has higher HMM probability — grammar check PASSED.")
    else:
        print("Result: scrambled sentence scored higher (rare with very short texts).")
    return lp_correct, lp_incorrect, sentence_log_prob


# ─────────────────────────────────────────────
# CELL 11 — WITH NLTK tagger (HiddenMarkovModelTagger)
# ─────────────────────────────────────────────
@app.cell
def _(brown, brown_tagged_sents, nltk):
    from nltk.tag import hmm as nltk_hmm

    # Train NLTK's built-in HMM tagger on Brown corpus
    trainer_11  = nltk_hmm.HiddenMarkovModelTrainer()
    hmm_tagger  = trainer_11.train_supervised(brown_tagged_sents[:40000])

    correct_sent_11   = "The cat sat on the mat".split()
    incorrect_sent_11 = "Cat the sat mat the on".split()

    nltk_tags_correct   = hmm_tagger.tag(correct_sent_11)
    nltk_tags_incorrect = hmm_tagger.tag(incorrect_sent_11)

    print("=== NLTK HMM — CORRECT SENTENCE ===")
    for w11, t11 in nltk_tags_correct:
        print(f"  {w11:15s} → {t11}")

    print("\n=== NLTK HMM — INCORRECT SENTENCE ===")
    for w11, t11 in nltk_tags_incorrect:
        print(f"  {w11:15s} → {t11}")
    return (
        correct_sent_11,
        hmm_tagger,
        incorrect_sent_11,
        nltk_hmm,
        nltk_tags_correct,
        nltk_tags_incorrect,
        trainer_11,
    )


# ─────────────────────────────────────────────
# CELL 12 — Grammaticality check WITH NLTK
# ─────────────────────────────────────────────
@app.cell
def _(
    correct_sent_11,
    hmm_tagger,
    incorrect_sent_11,
    math,
):
    lp_nltk_correct   = hmm_tagger.probability(
        hmm_tagger.tag(correct_sent_11))
    lp_nltk_incorrect = hmm_tagger.probability(
        hmm_tagger.tag(incorrect_sent_11))

    # probability() returns a raw probability; take log
    log_nltk_correct   = math.log(lp_nltk_correct   + 1e-300)
    log_nltk_incorrect = math.log(lp_nltk_incorrect + 1e-300)

    print(f"NLTK Log P(correct)   = {log_nltk_correct:.4f}")
    print(f"NLTK Log P(incorrect) = {log_nltk_incorrect:.4f}")

    if log_nltk_correct > log_nltk_incorrect:
        print("NLTK grammar check PASSED: correct sentence is more probable.")
    else:
        print("NLTK: scrambled sentence scored higher.")
    return log_nltk_correct, log_nltk_incorrect, lp_nltk_correct, lp_nltk_incorrect


# ─────────────────────────────────────────────
# CELL 13 — MANUAL SOLVED EXAMPLE (tiny toy corpus)
# ─────────────────────────────────────────────
@app.cell
def _(mo,):
    mo.md("""
## Manual Solved Example — Tiny Toy HMM

We use a **micro-corpus** of 3 sentences and 2 tags: **N** (Noun) and **V** (Verb).

### Toy Corpus

| Sentence |
|----------|
| (N:dog) (V:runs) |
| (N:cat) (V:eats) |
| (N:dog) (V:eats) |

---

### Step 1 — Transition Counts  (with START / END)

|       | N | V | END |
|-------|---|---|-----|
| START | 3 | 0 |  0  |
| N     | 0 | 3 |  0  |
| V     | 0 | 0 |  3  |

### Step 2 — Transition Probabilities  (add-1 smoothing, 3 destination states)

```
P(N | START) = (3+1)/(3+3) = 4/6 = 0.667
P(V | START) = (0+1)/(3+3) = 1/6 = 0.167
P(END|START) = (0+1)/(3+3) = 1/6 = 0.167

P(N | N)     = (0+1)/(3+3) = 1/6 = 0.167
P(V | N)     = (3+1)/(3+3) = 4/6 = 0.667
P(END| N)    = (0+1)/(3+3) = 1/6 = 0.167

P(N | V)     = (0+1)/(3+3) = 1/6 = 0.167
P(V | V)     = (0+1)/(3+3) = 1/6 = 0.167
P(END| V)    = (3+1)/(3+3) = 4/6 = 0.667
```

---

### Step 3 — Emission Counts

| Tag | dog | cat | runs | eats |
|-----|-----|-----|------|------|
|  N  |  2  |  1  |   0  |   0  |
|  V  |  0  |  0  |   1  |   2  |

### Step 4 — Emission Probabilities  (add-1 smoothing, 4 vocabulary words)

```
P(dog  | N) = (2+1)/(3+4) = 3/7 = 0.429
P(cat  | N) = (1+1)/(3+4) = 2/7 = 0.286
P(runs | N) = (0+1)/(3+4) = 1/7 = 0.143
P(eats | N) = (0+1)/(3+4) = 1/7 = 0.143

P(dog  | V) = (0+1)/(3+4) = 1/7 = 0.143
P(cat  | V) = (0+1)/(3+4) = 1/7 = 0.143
P(runs | V) = (1+1)/(3+4) = 2/7 = 0.286
P(eats | V) = (2+1)/(3+4) = 3/7 = 0.429
```

---

### Step 5 — Viterbi Decoding for  "dog eats"

**t = 1  (word = "dog")**

```
δ(N,1) = P(N|START) × P(dog|N) = 0.667 × 0.429 = 0.286
δ(V,1) = P(V|START) × P(dog|V) = 0.167 × 0.143 = 0.024
```

**t = 2  (word = "eats")**

```
δ(N,2) = max[ δ(N,1)×P(N|N), δ(V,1)×P(N|V) ] × P(eats|N)
       = max[ 0.286×0.167,   0.024×0.167    ] × 0.143
       = max[ 0.0478,         0.0040         ] × 0.143
       = 0.0478 × 0.143 = 0.00683     ← best prev = N

δ(V,2) = max[ δ(N,1)×P(V|N), δ(V,1)×P(V|V) ] × P(eats|V)
       = max[ 0.286×0.667,   0.024×0.167    ] × 0.429
       = max[ 0.1907,         0.0040         ] × 0.429
       = 0.1907 × 0.429 = 0.0818      ← best prev = N
```

**Termination**

```
δ(N,2) × P(END|N) = 0.00683 × 0.167 = 0.00114
δ(V,2) × P(END|V) = 0.0818  × 0.667 = 0.0546   ← winner
```

**Backtrack:**  best last tag = V, its best prev = N

**Result:  dog/N  eats/V**  — correct!

---

### Step 6 — Grammar Check on "dog eats" vs "eats dog"

```
"dog eats"  tag sequence N → V
  log P = log P(N|START) + log P(V|N) + log P(END|V)
        = log(0.667) + log(0.667) + log(0.667)
        = -0.405 + -0.405 + -0.405 = -1.215

"eats dog"  tag sequence V → N   (Viterbi gives V then N)
  log P = log P(V|START) + log P(N|V) + log P(END|N)
        = log(0.167) + log(0.167) + log(0.167)
        = -1.789 + -1.789 + -1.789 = -5.367
```

**"dog eats" has higher log probability (-1.215 > -5.367), so it is identified as the grammatically correct sentence.**
""")
    return


# ─────────────────────────────────────────────
# CELL 14 — Run the toy example in code
# ─────────────────────────────────────────────
@app.cell
def _(math,):
    # Toy transition matrix (rows = from, cols = to)
    # Order: START, N, V, END
    toy_A = {
        ("START","N"):   4/6, ("START","V"):   1/6, ("START","END"): 1/6,
        ("N",    "N"):   1/6, ("N",    "V"):   4/6, ("N",    "END"): 1/6,
        ("V",    "N"):   1/6, ("V",    "V"):   1/6, ("V",    "END"): 4/6,
    }

    # Toy emission matrix
    toy_B = {
        ("N","dog"):  3/7, ("N","cat"):  2/7, ("N","runs"): 1/7, ("N","eats"): 1/7,
        ("V","dog"):  1/7, ("V","cat"):  1/7, ("V","runs"): 2/7, ("V","eats"): 3/7,
    }

    tags_toy = ["N", "V"]

    def viterbi_toy(sentence):
        words = sentence.lower().split()
        T = len(words)
        vit  = {tag: [0.0]*T for tag in tags_toy}
        back = {tag: [None]*T for tag in tags_toy}

        # Init
        for tag in tags_toy:
            vit[tag][0] = toy_A.get(("START", tag), 1e-9) * toy_B.get((tag, words[0]), 1e-9)

        # Recursion
        for t in range(1, T):
            for tag in tags_toy:
                best_prob, best_prev = -1, None
                for prev in tags_toy:
                    p = vit[prev][t-1] * toy_A.get((prev, tag), 1e-9) * toy_B.get((tag, words[t]), 1e-9)
                    if p > best_prob:
                        best_prob, best_prev = p, prev
                vit[tag][t]  = best_prob
                back[tag][t] = best_prev

        # Termination
        best_last = max(tags_toy, key=lambda tag: vit[tag][T-1] * toy_A.get((tag,"END"),1e-9))
        path = [best_last]
        for t in range(T-1, 0, -1):
            path.insert(0, back[path[0]][t])

        return list(zip(words, path))

    def toy_log_prob_from_tags(tag_sequence):
        lp = 0.0
        prev = "START"
        for tag in tag_sequence:
            lp += math.log(toy_A.get((prev, tag), 1e-9))
            prev = tag
        lp += math.log(toy_A.get((prev, "END"), 1e-9))
        return lp

    # Decode
    result_correct_toy   = viterbi_toy("dog eats")
    result_incorrect_toy = viterbi_toy("eats dog")

    print("Toy Viterbi — 'dog eats' :", result_correct_toy)
    print("Toy Viterbi — 'eats dog' :", result_incorrect_toy)

    lp_toy_correct   = toy_log_prob_from_tags([t for _,t in result_correct_toy])
    lp_toy_incorrect = toy_log_prob_from_tags([t for _,t in result_incorrect_toy])

    print(f"\nLog P('dog eats')  = {lp_toy_correct:.4f}")
    print(f"Log P('eats dog')  = {lp_toy_incorrect:.4f}")
    verdict = "dog eats" if lp_toy_correct > lp_toy_incorrect else "eats dog"
    print(f"More grammatical sentence: '{verdict}'")
    return (
        lp_toy_correct,
        lp_toy_incorrect,
        result_correct_toy,
        result_incorrect_toy,
        tags_toy,
        toy_A,
        toy_B,
        toy_log_prob_from_tags,
        viterbi_toy,
        verdict,
    )


if __name__ == "__main__":
    app.run()