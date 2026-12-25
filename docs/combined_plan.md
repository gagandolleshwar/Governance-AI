# Plan for one score from both checks

Written on December 25, 2026, before any of the new answers were scored and before the new shop was written.

**Question.** The word count is better on long real answers, and the AI check is better on short shop answers. Is one score that uses both at least as good as the better one in each place?

**The score.** It adds up four things, each with a fixed weight: how many words of the answer are missing from the source, how many numbers are missing, the AI check's score for the worst sentence, and how many sentences the AI check calls wrong. The weights come from a logistic regression on the 1,500 RAGTruth answers that were already scored. They are in `src/support/source_check.py`. In the shop, an answer is held above -3.3, which I picked on the 220 good and wrong cases of the first two shops.

**What to expect.** The weights and the limit were fitted on these answers, so they can't prove anything:

| Already scored | Word count | AI check | Combined |
|---|---:|---:|---:|
| Bad real answers found reading 20%, each question scored with weights from other questions | 50.5% | 38.7% | 55.2% |
| Wrong shop answers stopped, of 60 | 30 | 56 | 56 |
| Good shop answers held, of 160 | 6 | 15 | 15 |

**The new answers, scored once.**

- **Real:** 1,800 RAGTruth answers to 300 training questions that nothing here has used. They are the next 300 by the same hash that picked the building questions.
- **Shop:** a third made-up shop, written after this file is committed. It has 80 good answers and 60 wrong ones. 30 of the wrong ones say the opposite of a page or change a fact in it. The other 30 add something that no page says. Claude writes them all.

**The rule.** The combined score goes into the shop only if both are true:

1. **Real answers:** it finds more bad answers than the word count and more than the AI check when reading 20%, and the 95% range of each gap is above zero (2,000 redraws of whole questions).
2. **Shop answers:** it stops at least as many of the 60 wrong answers as the better of the two checks, and holds at most 12 of the 80 good ones.

As in the shop today, the AI check on shop answers also holds any answer with a new number. The word count there holds an answer with more than one missing word or any new number.

The result is published either way. The weights, the limit and the prompts stay as they are in this commit.

## Added before the new shop was run

The third shop sells bikes. Two questions were reworded because the search did not find the page they are about.

## Result

The new answers were scored once, on December 25, 2026. **The combined score passed both parts of the rule, so the shop now uses it** (rules version 3).

| Real answers, reading 20% | Bad answers found | Combined is ahead by | 95% range |
|---|---:|---:|---|
| Word count | 44.2% | 3.3 points | 1.3 to 6.5 |
| AI check | 36.2% | 11.3 points | 7.7 to 15.5 |
| Combined | 47.5% | | |

558 of the 1,800 answers are bad, so even a perfect ranking would find only 64.5% of them when reading 20%.

| Third shop | Word count | AI check | Combined |
|---|---:|---:|---:|
| Changed facts stopped, of 30 | 2 | 23 | 22 |
| Added claims stopped, of 30 | 26 | 23 | 24 |
| All wrong answers stopped, of 60 | 28 | 46 | 46 |
| Good answers held by mistake, of 80 | 7 | 5 | 5 |

- **The gain is on real answers only.** In the shop, the combined score ties with the AI check.
- **The gain is smaller than expected.** The old answers suggested 4.7 points over the word count.
- **The AI check also did worse here** than on the first two shops, where it stopped 56 of 60 wrong answers.

One of the 40 machines for the real answers failed at the start. Its part was run again before anything was scored.

After this, I put the score in place of the AI check on the 400 older planted cases. The numbers stay the same in all five rows of both halves (`results/planted/build_combined.csv` and `closed_combined.csv`). Those cases had been seen, so this is a check of the change and not a new test.
