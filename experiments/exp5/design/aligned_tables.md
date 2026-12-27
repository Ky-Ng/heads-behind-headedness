# Experiment 5: the eight contrasts, aligned by position

Written by `design_figures.py` from the grammar, with the words of `contrasts.EXAMPLE` and no determiners. `<bos>` is position 0 and is left out; head-final word `k`, counted from 0, is predicted at position n + 1 + `k`, with n the sentence's number of head-initial words. M2 is read in each sentence where the relative clause's noun has just been written, so its two positions differ even where the sentences have one length. The relativizer measurement is the first design's M2 and is kept for the record.

### C1: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence

The adjective sentence is F005 `N [N V _] V` with an adjective (held out); the verb sentence is F007 `N [_ V N] V N` (held out).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | **chases** | vanishes | `<sep>` | angry | cat | chases | which | dog | vanishes |
| Verb sentence | dog | which | **hugs** | cat | **chases** | owl | `<sep>` | cat | hugs | which | dog | owl | chases |
| Read / patch |  |  | swapped word |  | shared verb; M1 |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 9 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 8 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 0 is predicted, position 7 of both sentences. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 5 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 2 is predicted, position 9 of both sentences.

### C2: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; after an inner clause

The adjective sentence is F030 `N [N [_ V] V _] V` with an adjective (in the training mixture); the verb sentence is F037 `N [_ V N [_ V]] V N` (held out).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | who | naps | **chases** | vanishes | `<sep>` | naps | who | angry | cat | chases | which | dog | vanishes |
| Verb sentence | dog | which | **hugs** | cat | who | naps | **chases** | owl | `<sep>` | naps | who | cat | hugs | which | dog | owl | chases |
| Read / patch |  |  | swapped word |  |  |  | shared verb; M1 |  |  |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 13 of the adjective sentence (head-final word 4, `chases`, is predicted) and position 12 of the verb sentence (head-final word 3, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 2 is predicted, position 11 of both sentences. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 7 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 4 is predicted, position 13 of both sentences.

### C3: `chases` closes relative clause 2 in the adjective sentence, the matrix clause in the verb sentence

The adjective sentence is F032 `N [_ V N [N V _]] V` with an adjective (in the training mixture); the verb sentence is F039 `N [_ V N [_ V N]] V N` (held out).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | sees | cat | who | **angry** | owl | **chases** | vanishes | `<sep>` | angry | owl | chases | who | cat | sees | which | dog | vanishes |
| Verb sentence | dog | which | sees | cat | who | **hugs** | owl | **chases** | bird | `<sep>` | owl | hugs | who | cat | sees | which | dog | bird | chases |
| Read / patch |  |  |  |  |  | swapped word |  | shared verb; M1 |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 12 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 11 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 10 of both sentences. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 8 of both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 12 of both sentences.

### C4: `chases` closes relative clause 2 in the adjective sentence, relative clause 1 in the verb sentence; on the subject

The adjective sentence is F034 `N [N [N V _] V _] V` with an adjective (in the training mixture); the verb sentence is F033 `N [N [_ V N] V _] V` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | cat | who | **angry** | owl | **chases** | follows | vanishes | `<sep>` | angry | owl | chases | who | cat | follows | which | dog | vanishes |
| Verb sentence | dog | which | cat | who | **hugs** | owl | **chases** | vanishes | `<sep>` | owl | hugs | who | cat | chases | which | dog | vanishes | | |
| Read / patch |  |  |  |  | swapped word |  | shared verb |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 12 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 10 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 10 of the adjective sentence and position 9 of the verb sentence. M1 is not reported: a verb follows the shared verb in both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 12 of the adjective sentence and position 11 of the verb sentence.

### C5: `chases` closes relative clause 2 in the adjective sentence, relative clause 1 in the verb sentence; on the object

The adjective sentence is F050 `N V N [N [N V _] V _]` with an adjective (in the training mixture); the verb sentence is F049 `N V N [N [_ V N] V _]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | sees | cat | which | owl | who | **angry** | bird | **chases** | follows | `<sep>` | dog | angry | bird | chases | who | owl | follows | which | cat | sees |
| Verb sentence | dog | sees | cat | which | owl | who | **hugs** | bird | **chases** | `<sep>` | dog | bird | hugs | who | owl | chases | which | cat | sees | | |
| Read / patch |  |  |  |  |  |  | swapped word |  | shared verb |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `bird` has just been written, position 14 of the adjective sentence (head-final word 3, `chases`, is predicted) and position 12 of the verb sentence (head-final word 2, `hugs`, is predicted). M0, the control: `logit(bird) − logit(angry)` where head-final word 1 is predicted, position 12 of the adjective sentence and position 11 of the verb sentence. M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 3 is predicted, position 14 of the adjective sentence and position 13 of the verb sentence.

### C1-trained: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; as C1, inside (1,2)

The adjective sentence is F081 `N [N V _] V N [_ V N [_ V]]` with an adjective (in the training mixture); the verb sentence is F079 `N [_ V N] V N [_ V N [_ V]]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | **chases** | admires | owl | who | watches | bird | which | vanishes | `<sep>` | angry | cat | chases | which | dog | vanishes | which | bird | watches | who | owl | admires |
| Verb sentence | dog | which | **hugs** | cat | **chases** | owl | who | watches | bird | which | vanishes | `<sep>` | cat | hugs | which | dog | vanishes | which | bird | watches | who | owl | chases | | |
| Read / patch |  |  | swapped word |  | shared verb; M1 |  |  |  |  |  |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 15 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 13 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 0 is predicted, position 13 of the adjective sentence and position 12 of the verb sentence. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 5 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 2 is predicted, position 15 of the adjective sentence and position 14 of the verb sentence.

### C2-trained: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; as C2, inside (2,1)

The adjective sentence is F062 `N [N [_ V] V _] V N [_ V]` with an adjective (in the training mixture); the verb sentence is F061 `N [_ V N [_ V]] V N [_ V]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | **angry** | cat | who | naps | **chases** | admires | owl | which | vanishes | `<sep>` | naps | who | angry | cat | chases | which | dog | vanishes | which | owl | admires |
| Verb sentence | dog | which | **hugs** | cat | who | naps | **chases** | owl | which | vanishes | `<sep>` | naps | who | cat | hugs | which | dog | vanishes | which | owl | chases | | |
| Read / patch |  |  | swapped word |  |  |  | shared verb; M1 |  |  |  |  |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `cat` has just been written, position 16 of the adjective sentence (head-final word 4, `chases`, is predicted) and position 14 of the verb sentence (head-final word 3, `hugs`, is predicted). M0, the control: `logit(cat) − logit(angry)` where head-final word 2 is predicted, position 14 of the adjective sentence and position 13 of the verb sentence. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 7 of both sentences. For the record, the relativizer measurement: `logit(which) − logit(chases)` where head-final word 4 is predicted, position 16 of the adjective sentence and position 15 of the verb sentence.

### C3-trained: `chases` closes relative clause 2 in the adjective sentence, the matrix clause in the verb sentence; as C3, inside (2,1)

The adjective sentence is F068 `N [_ V N [N V _]] V N [_ V]` with an adjective (in the training mixture); the verb sentence is F067 `N [_ V N [_ V N]] V N [_ V]` (in the training mixture).

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adjective sentence | dog | which | sees | cat | who | **angry** | owl | **chases** | admires | bird | which | vanishes | `<sep>` | angry | owl | chases | who | cat | sees | which | dog | vanishes | which | bird | admires |
| Verb sentence | dog | which | sees | cat | who | **hugs** | owl | **chases** | bird | which | vanishes | `<sep>` | owl | hugs | who | cat | sees | which | dog | vanishes | which | bird | chases | | |
| Read / patch |  |  |  |  |  | swapped word |  | shared verb; M1 |  |  |  | M0 (verb sentence) | M2 (verb sentence); M0 (adjective sentence) |  | M2 (adjective sentence) |  |  |  |  |  |  |  |  |  |  |

M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 15 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 13 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 13 of the adjective sentence and position 12 of the verb sentence. M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position 8 of both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 15 of the adjective sentence and position 14 of the verb sentence.
