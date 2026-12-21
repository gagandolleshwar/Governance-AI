# Governance AI: can simple signals catch bad AI answers?

I built a small detector that reads an AI answer and decides if a person should check it.
This repo shows how well it works, where it fails, and how my first evaluation misled me.

**Short version**

- Sixteen simple text features reach a weighted F1 of **0.708** on four quality labels. My target was 0.75, so I missed it.
- Three length features alone reach **0.652**. Most of the signal is answer length, not truth.
- MiniLM embeddings add no clear gain. They group answers by topic, not by quality.
- To keep false alarms under 5%, the detector can catch only about **35%** of bad answers.

![Dashboard with a threshold slider, detection rates and a calibration curve](docs/dashboard.png)

## The problem

AI systems write more answers than people can check. A detector can pick which ones to review.
But a detector makes two kinds of mistakes. It can miss a bad answer, and it can flag a good one.
I wanted to know how often each one happens, and whether the score can be trusted.

This is not an AI text detector. Every answer here was written by AI. The question is whether the answer is good.

## The data

- 1,200 answers to 300 prompts, in science, math, history and general knowledge.
- Each prompt has four answers, one for each label: `correct`, `partial`, `incorrect` and `needs_review`.
- The data is synthetic. Claude Sonnet 4.6 wrote each answer to fit its label. No person labeled the answers afterwards.

So these results describe this dataset. They do not show how the detector would do on real answers.

## The method

1. Take 16 features from each answer: length, word overlap with the prompt, hedge words, negations, numbers, reading ease, domain and complexity.
2. Turn each prompt and answer into a 384-number embedding with `all-MiniLM-L6-v2`.
3. Train logistic regression, random forest and SVM models.
4. Score every answer with a model that never saw its prompt.
5. Flag an answer when the chance of `incorrect` or `needs_review` passes a threshold.

## What I got wrong the first time

My first version used one random 80/20 split of the rows. It had three problems.

- **Prompts were split up.** In that split, 98.3% of test answers had another answer to the same prompt in training. Those siblings always have a different label, so they confuse the model. Keeping prompts together raised most scores.
- **PCA was fitted on all rows,** including the test rows. Now it is fitted on training rows only.
- **Word matching was wrong.** "Economic", "enough" and "north" all counted as "no". The negation count was 612. With whole words it is 230.

| Features | Model | First version, one split | Row split, 5 folds | Prompts kept together |
|---|---|---:|---:|---:|
| Length only (3) | Logistic regression | | 0.6505 | 0.6522 |
| **16 features** | **Logistic regression** | 0.6158 | 0.6983 | **0.7079** |
| 16 features | Random forest | 0.6060 | 0.6661 | 0.7087 |
| 16 features | SVM | 0.6217 | 0.6669 | 0.6952 |
| 16 features minus length (13) | Logistic regression | | 0.4594 | 0.4506 |
| Embeddings (384) | Logistic regression | 0.5252 | 0.5208 | 0.5469 |
| PCA-138 | Logistic regression | 0.3328 | 0.3411 | 0.4629 |
| Combined (400) | Logistic regression | 0.6446 | 0.6238 | 0.6483 |
| Combined (400), tuned | Logistic regression | | | 0.6994 |

All numbers are weighted F1. The last column also uses the fixed word matching. The fold columns are averages over 5 folds and 3 random seeds.
Logistic regression and random forest are tied at the top. I use logistic regression from here on because it is simpler.
In the first version, the SVM had an AUC of 0.8403 and the combined model had 0.8422.

My first version said the combined model was best. That does not hold up.
On the same held-out answers, the tuned combined model scores 0.0125 lower than the 16 features.
The 95% interval for that gap runs from 0.0399 lower to 0.0142 higher, so I can't tell them apart.

![Bar chart of weighted F1 for each feature set](results/figures/comparison.png)

## Why embeddings don't help

MiniLM puts texts about the same thing close together. A right answer and a wrong answer to the same question are about the same thing, so they land in the same place.
In the map below, topics form clear areas. Quality labels are spread everywhere.

![Embedding map split by topic and by quality label](results/figures/topic_vs_quality.png)

## Length is a shortcut

The correct answer is the longest one for 284 of the 300 prompts. All 237 answers over 300 characters are correct.
So the model learned that long means good. This hurts short correct answers.
At a threshold of 0.5, it flags 7.3% of all correct answers. For correct answers of 101 to 200 characters, it flags 15 of 25.

Two confident mistakes show the problem:

- **Good answer, flagged at 0.75.** "The chemical formula for water is H2O, meaning each molecule consists of two hydrogen atoms bonded to one oxygen atom."
- **Wrong answer, passed at 0.08.** "World War II ended in 1943 when the Allied forces defeated Germany."

The model does not know facts. It can't see that 1943 is wrong. More are in [confident_mistakes.csv](results/confident_mistakes.csv).

## Choosing a threshold

| Threshold | Flags that are right | Bad answers caught | Correct answers flagged | Partial answers flagged |
|---:|---:|---:|---:|---:|
| 0.3 | 69.0% | 96.5% | 9.7% | 77.0% |
| 0.5 | 73.6% | 87.5% | 7.3% | 55.3% |
| 0.7 | 81.2% | 58.2% | 1.7% | 25.3% |
| 0.8 | 88.1% | 33.2% | 0.7% | 8.3% |
| 0.9 | 95.5% | 7.0% | 0.0% | 0.7% |

Most false alarms are `partial` answers. They are true but incomplete, so whether that is a mistake depends on how the tool is used.

Picking a threshold on the same answers you test on makes it look better than it is.
So I picked it on training prompts and measured it on new ones:

| False alarm limit | False alarms on new prompts | Bad answers caught |
|---:|---:|---:|
| 5% | 4.7% | 34.5% |
| 1% | 0.8% | 9.5% |

If false alarms are expensive, this detector is not good enough to work alone.

![Line chart of detection and false alarm rates by threshold](results/figures/thresholds.png)

## Can the score be trusted?

Mostly, on this data. When the detector says 0.8 to 0.9, 86% of those answers really are bad.
The average calibration error is 0.028. The AUC for bad answers against the rest is 0.865.
With length features only, that AUC drops to 0.777.

![Calibration curve](results/figures/calibration.png)

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/gagandolleshwar/Governance-AI.git
cd Governance-AI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python run.py                        # rebuilds every number and chart, a few minutes
streamlit run dashboard/app.py       # opens the dashboard
pytest                               # runs the tests
```

The embeddings are saved in the repo, so nothing needs a model download or an API key.
GitHub runs the tests and `run.py` on every pull request.

| Path | What it holds |
|---|---|
| `run.py` | The full evaluation, start to finish |
| `src/detection.py` | Prompt splits, thresholds and calibration |
| `src/features.py` | The 16 features |
| `dashboard/app.py` | The dashboard |
| `results/` | Every table and chart used above |
| `notebooks/`, `experiments/` | My first version, kept as it was run |
| `docs/` | The original plan and progress log |

## Limits

- The answers and labels come from one AI model. There is no human check on the labels.
- Length and label are tied together because of how the data was made. Real answers may not work that way.
- I compared several models on the same folds and then reported one of the best, so its score may be slightly high.
- Prompts are short and in English, from four subjects.

## What I would do next

1. Have people label a set of real answers, and test on that.
2. Rebuild the data so all four labels have similar lengths. Then the model can't use the shortcut.
3. Add a local model as a judge that checks facts. It must score answers without seeing the labels, and I would save the script and every raw output so others can check it.

## Credit

I built this as an independent study project. My professor suggested the PCA, 3D map and high-dimensional experiments.
