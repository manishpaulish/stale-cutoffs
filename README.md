# Do confidence cut-offs survive further pretraining?

A language model can be told to answer only when it is confident enough. The cut-off is usually set on one version of the model and one set of questions. This study sets it on one pretraining checkpoint of [OLMo 2 1B](https://huggingface.co/allenai/OLMo-2-0425-1B) and then uses it, unchanged, on the others.

**Within the same kind of question, an old cut-off stayed safe as training went on. On other question sets it failed, and more training did not fix that.**

![results](results.png)

## Findings

The cut-off promises that at most 20% of the answers given are wrong, with 90% confidence.

1. **Forwards in training, it held on SciQ.** Cut-offs set on the checkpoints from 84B tokens onwards gave 8 to 15% errors on every later checkpoint (means over 500 random splits).
2. **It becomes too cautious.** The 84B cut-off lets the final model answer 72% of SciQ questions. A cut-off set on the final model itself lets it answer 99%.
3. **Backwards, it broke.** The final model's cut-off gave 21 to 38% errors on the earlier checkpoints.
4. **It failed on other question sets at every checkpoint.** With its own SciQ cut-off, the final model was wrong on 28% of the ARC-Easy questions it answered and 73% on OpenBookQA.
5. **Calibration improved where it was already good.** From 21B tokens to the final model, calibration error fell from 0.162 to 0.055 on SciQ, but only from 0.600 to 0.535 on OpenBookQA. There, confidence never separated right from wrong answers better than chance (AUROC 0.41 to 0.50).

## Method

- Six checkpoints: 21B, 84B, 336B, 1.3T and 4T tokens of the first training stage, and the final base model.
- SciQ test (1,000 questions), ARC-Easy test (500), OpenBookQA test (500). Four options each, shuffled, no examples in the prompt: `Question: ... Answer:`.
- The answer is the option with the highest summed log-probability. Confidence is that probability after normalising over the four options.
- Each split uses 500 SciQ questions to set the cut-off and the other 500 to test it. A test question is never used for calibration, also when the checkpoints differ.
- The cut-off is the most lenient one whose 90% Clopper-Pearson upper bound is within the limit, walking from strict to lenient in steps of 10 answers.
- All four options are scored in one pass. A 4-D attention mask hides them from each other. Checked against scoring one option at a time: largest difference 0.00002 (`check.txt`).

## Limits

- One model family, one size, one training run, six checkpoints. The last step also includes OLMo's second training stage, so it is not only "more tokens".
- **OpenBookQA accuracy is only 18 to 28% with this scoring, about chance.** Many of its questions are half sentences, and summed log-probability favours short, common options. So its failure partly measures the prompt and scoring, not only the model.
- With log-probability per character instead (`results_char.txt`), the final model's cut-off gives 16% errors on SciQ, 28% on ARC-Easy and 63% on OpenBookQA. Early cut-offs are much less stable there: few splits can certify one, and they answer very few questions.
- The 21B checkpoint could certify a cut-off in only 26% of the splits, so it is left out of panel b and finding 1.
- The walk checks many cut-offs in order, so the 90% confidence is approximate. On SciQ the limit was exceeded in 0 to 15% of splits when the cut-off was used on its own checkpoint (from 84B on).
- Weights were run in bfloat16.

Related: [Zhu et al. 2023](https://arxiv.org/abs/2311.13240) found that calibration improves over pretraining in Pythia. This study asks about reusing a fixed cut-off, not about calibration in general.

## Run it

```
pip install torch transformers pandas pyarrow scikit-learn scipy matplotlib
python3 extract.py                                    # downloads 6 GB per checkpoint, about 35 minutes on 2 CPU cores
python3 analyse.py data results_sum.json              # seconds to a minute; the saved scores are in data/
python3 analyse.py data results_char.json --norm char
python3 plot.py
```

First version AI-generated.
