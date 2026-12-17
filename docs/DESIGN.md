# Design choices

Why the experiments were set up this way. The steps are in [REPLICATION.md](REPLICATION.md) and the numbers in
[RESULTS.md](RESULTS.md).

## All experiments

| Choice | Reason |
|---|---|
| Four models from one family: 9B and 27B (dense), 35B-A3B and 122B-A10B (mixture-of-experts) | Size and architecture can be compared with fewer other differences. They still change together with training, so their effects cannot be fully separated |
| Same precision (BF16) for every model | Differences between models do not come from compression. Compressed (FP8) options exist in the configs but were not used |
| The persona text matches the dataset's byte for byte | Results can be compared with the published ones, and an edited prompt differs from the original only by the edit |
| Each job runs from a saved copy of the code and settings | Every result can be traced to a commit, and later edits cannot affect a running job |

## Experiment 1: accuracy

| Choice | Reason |
|---|---|
| Predictions are scored against the wave 1-3 answers | This is the dataset authors' rule. Wave 4 repeated the same questions and is used only to measure how consistent people are |
| All held-out questions go in one prompt | Same as the authors' pipeline, and far cheaper: each persona has about 28,000 tokens |
| Two controls: no persona, and demographics only | They show how much the rest of the persona adds |
| The median of the other participants as a baseline | It uses nothing about the individual. A model that really uses the persona should be able to beat it |
| Thinking on, temperature 1.0, presence penalty 1.5 | Chosen with a 50-person pilot. Without thinking, accuracy was clearly lower. At temperature 0.6, 38% of 9B's prompts hit the token limit |

## Experiment 2: robustness

| Choice | Reason |
|---|---|
| Ten edits: some should not matter (reordering, irrelevant items), some should (wrong answers) | A good simulator is stable in the first case and responds in the second |
| The unedited prompt is run twice | Answers are sampled, so two identical prompts already disagree. Only the change beyond that is counted |
| 300 people and two seeds; 100 people and one seed for 122B-A10B | Keeps the cost near that of Experiment 1. The samples are stratified by age, sex, education and party |
| The answers changed at 10% are also changed at 30% | The effect of the amount is measured within the same person |

`random` draws from all valid answers, including the original one, so about a third of the selected answers stay the same.

## Experiment 3: mechanism

| Choice | Reason |
|---|---|
| Only 27B and 35B-A3B | One dense and one mixture-of-experts model of similar accuracy |
| One question per prompt, no thinking, and a fixed start of the answer | The whole decision then happens at one token, where activations can be compared and changed |
| Four personas: own, none, a random stranger's, and one from someone who answered very differently | They separate "having a persona" from "having this person's persona" |
| Components are selected on one half of the people and tested on the other, then swapped | Avoids testing on the data used for selection |
| Five random control sets of the same size | They show how much any change of that size disturbs the model. Blocks are matched by layer type and, where possible, depth. Experts are matched by layer and by how often they are used |
| Activation patching in both models | It removes the whole persona effect from a block, and allows a like-for-like comparison |
| Mean ablation in 27B only | It removes only what differs between people. The 35B-A3B observation run does not save the averages it needs, so it was not run there |
| Expert masking in 35B-A3B only | Dense models have no experts |

## Known limits

- One model family and one survey.
- One run per model and condition for the main accuracy results.
- Experiment 3 uses non-thinking mode and six questions, so it may not carry over to the thinking runs.
- The decoding pilot has only 50 people and can show only differences of about 0.02 or more.
