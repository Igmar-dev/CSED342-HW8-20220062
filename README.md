# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

The baseline reached its lowest validation loss at step 5,000. Both scores below use the checkpoint from that step.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1726 | 8.0198 | 4,902,400 |

**Report:** [Final report PDF](report/final_report.pdf)

**Baseline checkpoint:** [best.pt](runs/baseline/best.pt)

See the [Problem 3 results](#validation-results) for the comparison of normalization and learning rate.

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

Clone this implementation of the [course template](https://github.com/CSED342-Postech/HW8).

```bash
git clone https://github.com/Igmar-dev/CSED342-HW8-20220062.git
cd CSED342-HW8-20220062
```

Run the remaining commands from your repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed. Do not change the data or tokenizer.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. This specifies the CUDA 11.8 environment. Request a GPU through the cluster before training. 

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

Tests may fail before all the related TODOs are implemented. Commit your implementation as you work.

## 3. Train, evaluate, and generate (Problem 2 Part B)

All four runs used Python 3.12, PyTorch 2.15.0 and Apple MPS. Each model trained for 5,000 steps with a batch size of 16, a context length of 128 and seed 2026. The training script evaluated validation loss every 100 steps and saved the lowest-loss checkpoint as `best.pt`. The test split was used only for the baseline.

### Evaluate the saved baseline

If `runs/baseline/best.pt` is available, these commands reproduce the two baseline scores and generate a sample without retraining.

```bash
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

### Train the baseline from scratch

The original training command was `python train.py --out runs/baseline --device auto`. Training requires a new or empty output directory, so the commands below use `runs/baseline_repro/` to preserve the saved model.

```bash
python train.py --out runs/baseline_repro --device auto
python evaluate.py --checkpoint runs/baseline_repro/best.pt --split val
python evaluate.py --checkpoint runs/baseline_repro/best.pt --split test
python sample.py --checkpoint runs/baseline_repro/best.pt --prompt "Once upon a time"
```

`--device auto` selects CUDA, Apple MPS or CPU, in that order. Scores and generated text can vary across devices. Evaluation writes `val_metrics.json` or `test_metrics.json` next to the checkpoint. A separate experiment log is not required.

## 4. Further improvements (Problem 3 — optional, up to 20 points)

### Validation results

The four runs isolate the effects of LayerNorm placement and peak learning rate. They use the same TinyStories splits, BPE-512 tokenizer, AdamW optimizer, 50-step warmup and cosine decay schedule. Each run reached its lowest validation loss at step 5,000.

| Run | Normalization | Peak learning rate | Validation PPL ↓ | Parameters | PPL reduction vs. baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Baseline (Problem 2) | Post-Norm | 0.0003 | 8.1726 | 4,902,400 | — |
| 3A | Pre-Norm | 0.0003 | 6.8652 | 4,902,912 | 16.00% |
| 3B | Post-Norm | 0.0006 | 6.2308 | 4,902,400 | 23.76% |
| 3C | Pre-Norm | 0.0006 | **5.9529** | 4,902,912 | **27.16%** |

3A moves LayerNorm before attention and the feed-forward network and adds a final LayerNorm before the output projection. This adds 512 parameters. 3B doubles the peak learning rate while keeping the baseline architecture. 3C combines both changes. At the higher learning rate, Pre-Norm reduced validation PPL by a further 4.46% relative to 3B. These comparisons use one seed.

### Reproduce the experiments

Each command independently trains one model and evaluates its best checkpoint on the validation split. The script saves each run in `runs/<experiment>/`. Each output directory must be new or empty.

```bash
python run_experiment.py pre_norm       # 3A
python run_experiment.py post_norm_lr6  # 3B
python run_experiment.py pre_norm_lr6   # 3C
```

To evaluate existing checkpoints without retraining, run the following commands.

```bash
python evaluate.py --checkpoint runs/pre_norm/best.pt --split val
python evaluate.py --checkpoint runs/post_norm_lr6/best.pt --split val
python evaluate.py --checkpoint runs/pre_norm_lr6/best.pt --split val
```

**Evaluation:** Up to 20 additional points will be awarded based on a qualitative assessment of your work, considering the improvement in validation PPL, the variety and depth of the methods attempted, the quality of implementation, and the explanation and analysis of results. A lower PPL alone does not guarantee full credit. Meaningful attempts that do not improve PPL will also be considered.

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
