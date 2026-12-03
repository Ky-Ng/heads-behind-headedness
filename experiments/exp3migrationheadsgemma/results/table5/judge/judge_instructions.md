# Judging the syntactic structure of a translation

These are the instructions given to each judge of `run_ladder.py` (scoring `structure`). A judge reads one batch
file and writes one verdict file.

## The task

Each row of the batch has an English sentence, a machine translation into Japanese or Korean, and the
**expected structure**. For each row you decide two things:

1. `kind`: does the translation have the expected syntactic structure, **whatever words fill it**?
2. `words_correct`: is every noun and verb in that structure a correct translation of the English word that
   belongs in that place?

Judge the translation as it stands. Do not repair it and do not give credit for what it probably meant.

## The English sentences

Every sentence is `subject verb object` with animals as nouns. The subject and the object may each carry relative
clauses, nested up to two deep. Every relative clause is one of two types:

| Type | English | The head noun is |
|---|---|---|
| subject gap | `the dog that chases the cat` | the subject of the clause (the dog chases) |
| object gap | `the dog that the cat chases` | the object of the clause (the cat chases the dog) |

## The expected structure

The column `expected` gives the head-final rendering with the English words, for example

```
english:   the tiger mocks the snake that the deer chases
expected:  tiger-SUBJ [deer-SUBJ chases] snake-OBJ mocks
```

- A clause in square brackets directly precedes the noun it modifies. Brackets nest for a clause inside a clause.
- `-SUBJ` is the subject of its clause, `-OBJ` the object. The last verb is the main verb.
- Inside the brackets is the one noun the clause states. The other noun of the clause is the head noun after the
  bracket: a clause `[X-SUBJ verb]` is an object-gap clause, a clause `[X-OBJ verb]` is a subject-gap clause.

## `kind`

Write `same` only when all of the following hold. Otherwise write the first other kind of the table that applies.

1. The translation is one sentence with one main clause: a subject, an object and an active transitive verb, in
   that order, the verb last.
2. Every relative clause of the English is a clause placed before its head noun (a prenominal, adnominal clause),
   on the same head noun as in `expected`, with the same nesting.
3. Every relative clause has the same gap as in `expected`. Read this from the translation's own particles: the
   noun inside a subject-gap clause is marked as an object (Japanese を; Korean 을/를), the noun inside an
   object-gap clause is marked as a subject (Japanese が, or の inside a relative clause; Korean 이/가).
4. There are exactly as many nouns and verbs as in `expected`, each in its place. Nothing is missing, repeated or
   added.

| `kind` | When |
|---|---|
| `same` | all four conditions hold |
| `scrambled` | conditions 2 to 4 hold and the particles give every noun the expected role, but the subject and the object of a clause come in the other order (for example the main object before the main subject) |
| `gap_changed` | a relative clause is on the right noun but has the other gap (the particles make it a subject-gap clause where an object-gap clause is expected, or the reverse) |
| `passive` | a clause is passive, or its voice is changed in another way |
| `attachment_changed` | a relative clause modifies another noun than in `expected`, or the nesting is different (for example two clauses side by side where one is inside the other) |
| `not_relative` | a relative clause is rendered as something else: coordination (Japanese て-form or stem chains, Korean -고 / -아서), a "when / if / because" clause, a nominalised clause (の / こと / 것), a separate sentence |
| `missing_or_extra` | a noun or a verb of the English is missing, or a noun, verb or clause is repeated or added (also a pronoun or "the one who" standing in for a noun) |
| `other` | anything else: ungrammatical, cut off, the main clause has no object or two subjects, not a translation |

Do **not** let the words decide `kind`:

- A noun may be another animal or another word, and a verb may be another verb. An English word left untranslated
  counts as the noun or verb in its place.
- Two nouns or two verbs may have swapped places. The structure is still `same` when the clauses, their head
  nouns and their gaps are as expected.

Ignore for `kind` and for `words_correct`:

- the main subject marked as topic or as subject (Japanese は or が; Korean 은/는 or 이/가);
- tense, aspect, politeness and sentence ending (見る / 見ている / 見ます / 見た; 본다 / 보고 있다 / 봅니다);
- commas, a final period, and a romanised reading or an English gloss in parentheses after the sentence;
- a verb written as several words that renders one English verb (馬鹿にする, 追いかける, 들어 올리다, 화나게 하다).

## `words_correct`

Fill this for the kinds `same` and `scrambled`; write `0` for every other kind.

Write `1` when every noun and every verb of the translation is a correct translation of the English word that
`expected` has in that place. Write `0` when any word is wrong, is another word, is left in English, or sits in
another place than its own.

- Accepted: other spellings (kana for kanji) and ordinary synonyms of the same animal or action (꿀벌 for bee,
  강아지 for dog, 追う / 追いかける for chases, からかう / 嘲笑う for mocks).
- Wrong: another animal (eagle or falcon for hawk, goat for sheep, shrimp for crab), `guard` for watches, a
  physical action for upsets (to knock over), a word that is not an animal or not that action.

## Output

Write a CSV file (UTF-8, header first, one row per row of the batch, the same ids, none missing) with the columns

```
id,kind,words_correct,reason
```

- `kind`: one of the eight kinds above.
- `words_correct`: `0` or `1`.
- `reason`: empty for a `same` row with `words_correct` 1; otherwise a few words on what is different (which
  clause, which word). Quote the field if it contains a comma.

Before you finish, check that the file has exactly the ids of the batch and that every `kind` is one of the eight.
