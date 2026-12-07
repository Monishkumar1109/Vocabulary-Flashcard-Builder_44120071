# Test Log

Model: `llama-3.3-70b-versatile` (change if you used another) | Prompt version for round 1: `v1` | Date: ____

> Fill the Result column with PASS / FAIL after running each test in the app. Nothing below has been run yet.

## Round 1 (prompt v1)
| # | Input | Expected | Result | Notes |
|---|---|---|---|---|
| 1 | Sample CSV loads, preview shown | 62 rows shown | ☐ | |
| 2 | Empty CSV | Clear "file is empty" error | ☐ | |
| 3 | CSV with wrong columns | Error lists missing columns | ☐ | |
| 4 | Filter Advanced + unlearned only | Only those rows; counts match pandas | ☐ | |
| 5 | Generate for 5 Basic words | 2 sentences + synonyms/antonyms JSON each | ☐ | |
| 6 | Sentence uses the CSV meaning (check 5 words by eye) | Meaning check passes, no mismatch | ☐ | |
| 7 | `edge_cases.csv`: "bank" (noun, money) | Sentences about a money institution | ☐ | |
| 8 | `edge_cases.csv`: "bank" (verb, tilt aircraft) | Sentences about tilting a plane | ☐ | |
| 9 | `edge_cases.csv`: misspelt "recieve" / "ephemaral" | Handled without a crash (record what the AI does) | ☐ | |
| 10 | Quiz with 5 questions | One blank each, answer key correct, 4 options | ☐ | |
| 11 | Mark a word learned, check Progress tab | Learned count +1, % updates | ☐ | |
| 12 | Download updated CSV | File has the new Yes value | ☐ | |
| 13 | Remove the API key | Clear message, AI buttons disabled | ☐ | |

## Improvement (ONE prompt change)
Change: v1 -> v2 adds the rule *"If the word has other common meanings (e.g. 'bank'), make the context of each sentence unmistakably point to the given meaning."*

Re-test tests 6, 7, 8 with `v2`:
| Test | v1 | v2 |
|---|---|---|
| 6 | ☐ | ☐ |
| 7 | ☐ | ☐ |
| 8 | ☐ | ☐ |

Honest conclusion (did it help? by how much? any new problems?): ____

## Responsible AI: synonym check against a dictionary (10 words)
| Word | AI synonyms | Dictionary used | Correct? |
|---|---|---|---|
| 1 | | | ☐ |
| 2 | | | ☐ |
| 3 | | | ☐ |
| 4 | | | ☐ |
| 5 | | | ☐ |
| 6 | | | ☐ |
| 7 | | | ☐ |
| 8 | | | ☐ |
| 9 | | | ☐ |
| 10 | | | ☐ |

Offensive-content check of generated sentences: ____
