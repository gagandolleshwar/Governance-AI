# Plan for the closed half

Written before any score was made on the closed half (2,294 answers).

**Question.** If a person can read only 20% of the answers, do the model checks help them find more bad ones?

**Final setup.** A logistic regression over the word model's score, the 10 text features and all three checks: the repeat check (qwen2.5:3b, compared by gemma3:4b), the small judge (gemma3:4b) and the big judge (gemma3:12b). It is trained on the first half only.

**Baseline to beat.** The word model alone. It asks no model anything. It was the strongest cheap ranking on the first half.

**Rule.** The checks pass if the final setup finds a larger share of bad answers than the word model in the top 20%, and the 95% interval of that gap is above zero. Anything else means they did not help.

**If they fail.** I publish the result and do not build the review queue or the API on top of them.

**What the first half said.** The word model found 41.7%. The final setup found 41.3%. No mix of checks was clearly better than the word model, so I expect the checks to fail here too. I picked the setup with every check because it gives them their best chance.

**Also reported, but not used for the decision.** The same table without stock phrases such as "as an AI language model", and without the answers where all three checks disagree with the human label. That last table favors the checks, because the checks chose which answers to drop.

## Correction, added before any score was made on the closed half

A code review found that the first-half numbers above came from one random cut into folds, and that the cut was unlucky for the checks. I now average over 10 cuts. The rule, the final setup and the baseline stay the same.

| First half, reading 20% | Bad answers found |
|---|---:|
| Word model | 40.4% |
| Final setup | 42.8% |
| Gap, with 95% interval | +2.4 points (-0.2 to +5.0) |

So the checks may help a little, and my guess above that they would fail was too sure.

This test can only confirm a gain of about 3 points or more. If the true gain is 2.4 points, I estimate about a 3 in 10 chance of a pass. A fail therefore means "no clear gain", not "the checks do nothing". I will publish the gap and its interval either way.

## Result

The closed half was scored once, on December 21, 2026. **The final setup passed the rule.**

| Closed half, reading 20% | Bad answers found |
|---|---:|
| Word model | 40.3% |
| Final setup | 44.8% |
| Gap, with 95% interval | +4.5 points (+0.75 to +7.42) |

After seeing this, I asked a second question that was not in the plan: how much of the gain comes from the checks, and how much from the text features? Against the word model plus text features, the gap is +2.6 points (-0.71 to +5.54). So the setup as a whole beats the word model, but the closed half does not clearly show that the model checks are the reason.
