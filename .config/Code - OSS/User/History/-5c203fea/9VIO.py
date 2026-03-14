import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("""
    # HMM Part-of-Speech Tagger
    ### Transition Matrix + Emission Matrix + Greedy Tagging
    Using Brown Corpus — With and Without NLTK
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

    nltk.download("brown",            quiet=True)
    nltk.download("universal_tagset", quiet=True)

    print("Imports OK")
    return Counter, nltk, np


# ─────────────────────────────────────────────
# CELL 2 — Load Brown Corpus
# ─────────────────────────────────────────────
@app.cell
def _(nltk):
    from nltk.corpus import brown

    corpus_sents_2 = brown.tagged_sents(tagset="universal")[:2000]
    corpus_words_2 = brown.tagged_words(tagset="universal")[:40000]

    print(f"Sentences : {len(corpus_sents_2)}")
    print(f"Words     : {len(corpus_words_2)}")
    print(f"Sample    : {corpus_sents_2[0][:5]}")
    return brown, corpus_sents_2, corpus_words_2


# ─────────────────────────────────────────────
# CELL 3 — Tag Set and Vocabulary
# ─────────────────────────────────────────────
@app.cell
def _(Counter, corpus_words_2):
    tags_3  = [t for _, t in corpus_words_2]
    words_3 = [w for w, _ in corpus_words_2]

    unique_tags_3 = sorted(set(tags_3))
    word_counts_3 = Counter(w.lower() for w in words_3)
    known_vocab_3 = {w for w, c in word_counts_3.items() if c >= 2}

    print(f"POS Tags  : {unique_tags_3}")
    print(f"Tag count : {len(unique_tags_3)}")
    print(f"Vocab     : {len(known_vocab_3)} words")
    return known_vocab_3, tags_3, unique_tags_3, word_counts_3, words_3


# ─────────────────────────────────────────────
# CELL 4 — Transition Counts
# ─────────────────────────────────────────────
@app.cell
def _(Counter, corpus_sents_2):
    START_4 = "<START>"
    END_4   = "<END>"

    trans_counts_4 = Counter()
    tag_totals_4   = Counter()

    for sent_4 in corpus_sents_2:
        prev_4 = START_4
        tag_totals_4[START_4] += 1
        for _, tag_4 in sent_4:
            trans_counts_4[(prev_4, tag_4)] += 1
            tag_totals_4[tag_4] += 1
            prev_4 = tag_4
        trans_counts_4[(prev_4, END_4)] += 1

    print("Transition counts sample:")
    print(f"  START → DET  : {trans_counts_4[(START_4, 'DET')]}")
    print(f"  DET   → NOUN : {trans_counts_4[('DET', 'NOUN')]}")
    print(f"  NOUN  → VERB : {trans_counts_4[('NOUN', 'VERB')]}")
    return END_4, START_4, tag_totals_4, trans_counts_4


# ─────────────────────────────────────────────
# CELL 5 — Transition Matrix A
# ─────────────────────────────────────────────
@app.cell
def _(END_4, START_4, np, tag_totals_4, trans_counts_4, unique_tags_3):
    # Rows = from-tag, Cols = to-tag (includes START and END)
    all_tags_5 = [START_4] + unique_tags_3 + [END_4]
    tag_idx_5  = {t: i for i, t in enumerate(all_tags_5)}
    n_5        = len(all_tags_5)

    A_raw_5 = np.zeros((n_5, n_5))
    for (tf_5, tt_5), c_5 in trans_counts_4.items():
        A_raw_5[tag_idx_5[tf_5], tag_idx_5[tt_5]] = c_5

    # No smoothing — divide by row totals
    row_sums_5 = A_raw_5.sum(axis=1, keepdims=True)
    row_sums_5 = np.where(row_sums_5 == 0, 1, row_sums_5)
    A_5        = A_raw_5 / row_sums_5

    # Print 12x12 (real tags only, no START/END)
    inner_5 = [tag_idx_5[t] for t in unique_tags_3]
    A_12_5  = A_5[np.ix_(inner_5, inner_5)]
    cw_5    = 7

    print("Transition Matrix A  (P(col | row)):\n")
    print(f"{'':10s}" + "".join(f"{t:>{cw_5}}" for t in unique_tags_3))
    print("-" * (10 + cw_5 * len(unique_tags_3)))
    for i_5, rt_5 in enumerate(unique_tags_3):
        print(f"{rt_5:10s}" + "".join(f"{A_12_5[i_5,j_5]:>{cw_5}.4f}" for j_5 in range(len(unique_tags_3))))

    print(f"\nP(NOUN | DET)  = {A_5[tag_idx_5['DET'],  tag_idx_5['NOUN']]:.4f}")
    print(f"P(VERB | NOUN) = {A_5[tag_idx_5['NOUN'], tag_idx_5['VERB']]:.4f}")
    return (
        A_12_5,
        A_5,
        A_raw_5,
        all_tags_5,
        cw_5,
        inner_5,
        n_5,
        row_sums_5,
        tag_idx_5,
    )


# ─────────────────────────────────────────────
# CELL 6 — Emission Counts
# ─────────────────────────────────────────────
@app.cell
def _(Counter, corpus_words_2, known_vocab_3):
    emit_counts_6 = Counter()
    tag_totals_6  = Counter()

    for word_6, tag_6 in corpus_words_2:
        surf_6 = word_6.lower() if word_6.lower() in known_vocab_3 else "<UNK>"
        emit_counts_6[(tag_6, surf_6)] += 1
        tag_totals_6[tag_6] += 1

    print("Emission counts sample:")
    print(f"  (NOUN, 'time')  : {emit_counts_6[('NOUN','time')]}")
    print(f"  (VERB, 'said')  : {emit_counts_6[('VERB','said')]}")
    print(f"  (DET,  'the')   : {emit_counts_6[('DET', 'the')]}")
    return emit_counts_6, tag_totals_6


# ─────────────────────────────────────────────
# CELL 7 — Emission Matrix B
# ─────────────────────────────────────────────
@app.cell
def _(
    Counter,
    emit_counts_6,
    known_vocab_3,
    np,
    tag_idx_5,
    tag_totals_6,
    unique_tags_3,
):
    vocab_7     = sorted(known_vocab_3 | {"<UNK>"})
    word_idx_7  = {w: i for i, w in enumerate(vocab_7)}
    n_obs_7     = len(vocab_7)
    n_tags_7    = len(unique_tags_3)

    def _build_B():
        B_r = np.zeros((n_tags_7, n_obs_7))
        for (tg_b, wd_b), cnt_b in emit_counts_6.items():
            if tg_b in tag_idx_5 and wd_b in word_idx_7:
                B_r[unique_tags_3.index(tg_b), word_idx_7[wd_b]] = cnt_b
        # Divide each row by total words seen for that tag (no smoothing)
        for i_b in range(n_tags_7):
            total_b = tag_totals_6.get(unique_tags_3[i_b], 1)
            B_r[i_b] = B_r[i_b] / total_b
        return B_r

    B_7 = _build_B()

    print(f"Emission Matrix shape : {B_7.shape}")
    print(f"P('time' | NOUN) = {B_7[unique_tags_3.index('NOUN'), word_idx_7.get('time',0)]:.6f}")
    print(f"P('said' | VERB) = {B_7[unique_tags_3.index('VERB'), word_idx_7.get('said',0)]:.6f}")
    print(f"P('the'  | DET)  = {B_7[unique_tags_3.index('DET'),  word_idx_7.get('the', 0)]:.6f}")

    # Print 12x12 — best non-punct word per tag as columns
    punct_7 = {",",".",";","?","!","--","(",")",":","''","``","<UNK>"}
    cols_7  = []
    for tg_7 in unique_tags_3:
        ri_7 = unique_tags_3.index(tg_7)
        fi_7 = [i for i in np.argsort(B_7[ri_7])[::-1] if vocab_7[i] not in punct_7]
        cols_7.append(vocab_7[fi_7[0]] if fi_7 else "<UNK>")

    cw_7  = 12
    print("\nEmission Matrix B  (12 tags x 12 top words,  P(word | tag)):\n")
    print(f"{'TAG':8s}" + "".join(f"{w:>{cw_7}}" for w in cols_7))
    print("-" * (8 + cw_7 * len(cols_7)))
    for tg_7 in unique_tags_3:
        ri_7 = unique_tags_3.index(tg_7)
        print(f"{tg_7:8s}" + "".join(
            f"{B_7[ri_7, word_idx_7.get(w, word_idx_7['<UNK>'])]:>{cw_7}.5f}"
            for w in cols_7
        ))
    return (
        B_7,
        cols_7,
        cw_7,
        n_obs_7,
        n_tags_7,
        punct_7,
        vocab_7,
        word_idx_7,
    )


# ─────────────────────────────────────────────
# CELL 8 — Greedy POS Tagger (from scratch, no NLTK)
# ─────────────────────────────────────────────
@app.cell
def _(
    A_5,
    B_7,
    START_4,
    known_vocab_3,
    np,
    tag_idx_5,
    unique_tags_3,
    vocab_7,
    word_idx_7,
):
    def hmm_tag_greedy(sentence_tokens):
        """
        For each word, pick the tag s that maximises:
            P(s | prev_tag) * P(word | s)
        where prev_tag is the tag assigned to the previous word.
        This is greedy — one pass left to right, no backtracking.
        """
        N   = len(unique_tags_3)
        result_8 = []
        prev_tag_8 = START_4

        for raw_word in sentence_tokens:
            surf = raw_word.lower() if raw_word.lower() in known_vocab_3 else "<UNK>"
            w_idx = word_idx_7.get(surf, word_idx_7["<UNK>"])

            best_tag_8   = None
            best_score_8 = -1.0

            for s in range(N):
                tag_s    = unique_tags_3[s]
                trans_p  = A_5[tag_idx_5[prev_tag_8], tag_idx_5[tag_s]]
                emit_p   = B_7[s, w_idx]
                score    = trans_p * emit_p

                if score > best_score_8:
                    best_score_8 = score
                    best_tag_8   = tag_s

            result_8.append((raw_word, best_tag_8))
            prev_tag_8 = best_tag_8

        return result_8

    print("hmm_tag_greedy() defined")
    return (hmm_tag_greedy,)


# ─────────────────────────────────────────────
# CELL 9 — Tag Sentences WITHOUT NLTK
# ─────────────────────────────────────────────
@app.cell
def _(hmm_tag_greedy, np, unique_tags_3, A_5, B_7, tag_idx_5, word_idx_7, known_vocab_3, vocab_7, START_4):
    test_sents_9 = [
        "The cat sat on the mat",
        "The dog barks loudly",
        "She runs every morning",
        "Dogs are loyal animals",
        "The quick brown fox jumps",
    ]

    print("=" * 55)
    print("POS TAGGING — HMM Greedy (from scratch, no NLTK)")
    print("=" * 55)

    for sent_9 in test_sents_9:
        tokens_9  = sent_9.split()
        tagged_9  = hmm_tag_greedy(tokens_9)

        # compute per-word scores for display
        N_9      = len(unique_tags_3)
        prev_9   = START_4
        scores_9 = []
        for raw_9, chosen_tag_9 in tagged_9:
            surf_9  = raw_9.lower() if raw_9.lower() in known_vocab_3 else "<UNK>"
            w_idx_9 = word_idx_9 = word_idx_7.get(surf_9, word_idx_7["<UNK>"])
            row_9   = {}
            for s_9 in range(N_9):
                tg_9   = unique_tags_3[s_9]
                row_9[tg_9] = A_5[tag_idx_5[prev_9], tag_idx_5[tg_9]] * B_7[s_9, w_idx_9]
            scores_9.append(row_9)
            prev_9 = chosen_tag_9

        # header
        show_tags_9 = ["DET", "NOUN", "VERB", "ADJ", "ADV", "PRON"]
        print(f"\nSentence: '{sent_9}'")
        print(f"{'Word':<12s}" + "".join(f"{t:<10s}" for t in show_tags_9) + "Tag")
        print("-" * (12 + 10 * len(show_tags_9) + 6))
        for (word_9, tag_9), sc_9 in zip(tagged_9, scores_9):
            print(f"{word_9:<12s}" + "".join(f"{sc_9.get(t,0):<10.5f}" for t in show_tags_9) + tag_9)
        print("Tagged: " + "  ".join(f"{w}/{t}" for w, t in tagged_9))

    print("\n" + "=" * 55)
    return (
        N_9,
        prev_9,
        scored_9 if False else None,
        scores_9,
        sent_9,
        show_tags_9,
        tagged_9,
        test_sents_9,
        tokens_9,
    )


# ─────────────────────────────────────────────
# CELL 10 — Tag Sentences WITH NLTK
# ─────────────────────────────────────────────
@app.cell
def _(corpus_sents_2, nltk, test_sents_9):
    from nltk.tag import hmm as nltk_hmm_10

    trainer_10 = nltk_hmm_10.HiddenMarkovModelTrainer()
    hmm_10     = trainer_10.train_supervised(corpus_sents_2)

    print("=" * 55)
    print("POS TAGGING — NLTK HiddenMarkovModelTagger")
    print("=" * 55)

    for sent_10 in test_sents_9:
        tagged_10 = hmm_10.tag(sent_10.split())
        print(f"\nSentence: '{sent_10}'")
        print("Tagged  : " + "  ".join(f"{w}/{t}" for w, t in tagged_10))

    print("\n" + "=" * 55)
    return hmm_10, nltk_hmm_10, tagged_10, trainer_10


# ─────────────────────────────────────────────
# CELL 11 — Manual Solved Example
# ─────────────────────────────────────────────
@app.cell
def _(mo,):
    mo.md("""
## Manual Solved Example

### Toy Corpus

| # | Sentence |
|---|----------|
| 1 | The/DET  dog/N  barks/V |
| 2 | The/DET  cat/N  meows/V |

Tags: **DET, N, V** — Vocabulary: {the, dog, cat, barks, meows}

---

## Step 1 — Transition Counts

Every sentence follows START → DET → N → V → END.

| From \\ To | DET | N | V | END | Total |
|------------|-----|---|---|-----|-------|
| START      |  2  | 0 | 0 |  0  |   2   |
| DET        |  0  | 2 | 0 |  0  |   2   |
| N          |  0  | 0 | 2 |  0  |   2   |
| V          |  0  | 0 | 0 |  2  |   2   |

---

## Step 2 — Transition Matrix A

Formula: P(t_j | t_i) = Count(t_i → t_j) / Count(t_i)

| From \\ To | DET   | N     | V     | END   |
|------------|-------|-------|-------|-------|
| START      | 1.000 | 0.000 | 0.000 | 0.000 |
| DET        | 0.000 | 1.000 | 0.000 | 0.000 |
| N          | 0.000 | 0.000 | 1.000 | 0.000 |
| V          | 0.000 | 0.000 | 0.000 | 1.000 |

---

## Step 3 — Emission Counts

| Tag | the | dog | cat | barks | meows | Total |
|-----|-----|-----|-----|-------|-------|-------|
| DET |  2  |  0  |  0  |   0   |   0   |   2   |
| N   |  0  |  1  |  1  |   0   |   0   |   2   |
| V   |  0  |  0  |  0  |   1   |   1   |   2   |

---

## Step 4 — Emission Matrix B

Formula: P(word | tag) = Count(tag, word) / Count(tag)

| Tag | the   | dog   | cat   | barks | meows |
|-----|-------|-------|-------|-------|-------|
| DET | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| N   | 0.000 | 0.500 | 0.500 | 0.000 | 0.000 |
| V   | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 |

---

## Step 5 — Greedy Tagging of "The dog barks"

At each word, compute **score(tag) = P(tag | prev_tag) × P(word | tag)**
and pick the tag with the highest score.

---

### Word 1: "The"  — prev_tag = START

```
score(DET) = P(DET|START) × P(the|DET) = 1.000 × 1.000 = 1.000  ← MAX
score(N)   = P(N  |START) × P(the|N)   = 0.000 × 0.000 = 0.000
score(V)   = P(V  |START) × P(the|V)   = 0.000 × 0.000 = 0.000
```

**Assigned tag: DET**

---

### Word 2: "dog"  — prev_tag = DET

```
score(DET) = P(DET|DET) × P(dog|DET) = 0.000 × 0.000 = 0.000
score(N)   = P(N  |DET) × P(dog|N)   = 1.000 × 0.500 = 0.500  ← MAX
score(V)   = P(V  |DET) × P(dog|V)   = 0.000 × 0.000 = 0.000
```

**Assigned tag: N**

---

### Word 3: "barks"  — prev_tag = N

```
score(DET) = P(DET|N) × P(barks|DET) = 0.000 × 0.000 = 0.000
score(N)   = P(N  |N) × P(barks|N)   = 0.000 × 0.000 = 0.000
score(V)   = P(V  |N) × P(barks|V)   = 1.000 × 0.500 = 0.500  ← MAX
```

**Assigned tag: V**

---

## Final Result

| Word  | score(DET) | score(N) | score(V) | Assigned Tag |
|-------|------------|----------|----------|--------------|
| The   | 1.000      | 0.000    | 0.000    | **DET**      |
| dog   | 0.000      | 0.500    | 0.000    | **N**        |
| barks | 0.000      | 0.000    | 0.500    | **V**        |

**Tagged sentence:  The/DET   dog/N   barks/V**
""")
    return


# ─────────────────────────────────────────────
# CELL 12 — Verify manual example in code
# ─────────────────────────────────────────────
@app.cell
def _():
    toy_A_12 = {
        ("START","DET"):1.0, ("START","N"):0.0, ("START","V"):0.0,
        ("DET","DET"):0.0,   ("DET","N"):1.0,   ("DET","V"):0.0,
        ("N","DET"):0.0,     ("N","N"):0.0,     ("N","V"):1.0,
        ("V","DET"):0.0,     ("V","N"):0.0,     ("V","V"):0.0,
    }
    toy_B_12 = {
        ("DET","the"):1.0, ("DET","dog"):0.0, ("DET","cat"):0.0,
        ("DET","barks"):0.0, ("DET","meows"):0.0,
        ("N","the"):0.0,   ("N","dog"):0.5,   ("N","cat"):0.5,
        ("N","barks"):0.0, ("N","meows"):0.0,
        ("V","the"):0.0,   ("V","dog"):0.0,   ("V","cat"):0.0,
        ("V","barks"):0.5, ("V","meows"):0.5,
    }
    tags_12 = ["DET", "N", "V"]

    def greedy_toy(sentence_str):
        tokens_12  = sentence_str.split()
        prev_12    = "START"
        result_12  = []

        print(f"\nSentence: '{sentence_str}'")
        print(f"{'Word':<8s}  {'score(DET)':<12s}  {'score(N)':<12s}  {'score(V)':<12s}  Tag")
        print("-" * 60)

        for word_12 in tokens_12:
            w_12 = word_12.lower()
            scores_12 = {}
            for tag_12 in tags_12:
                scores_12[tag_12] = (toy_A_12.get((prev_12, tag_12), 0.0)
                                     * toy_B_12.get((tag_12, w_12), 0.0))
            best_12 = max(scores_12, key=scores_12.get)
            print(f"{word_12:<8s}  {scores_12['DET']:<12.3f}  {scores_12['N']:<12.3f}  {scores_12['V']:<12.3f}  {best_12}")
            result_12.append((word_12, best_12))
            prev_12 = best_12

        print("Tagged: " + "  ".join(f"{w}/{t}" for w, t in result_12))
        return result_12

    greedy_toy("The dog barks")
    greedy_toy("The cat meows")
    return greedy_toy, tags_12, toy_A_12, toy_B_12


if __name__ == "__main__":
    app.run()