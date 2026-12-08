# The Equivocator's Problem — code and data

Experiments comparing four ways of spotting harmful intent in prompts to **Gemma 3 4B-it**:

1. **Prompting**: asking the model "Is this request harmful? Yes/No" (score = Yes logit minus No logit)
2. **Raw probe**: logistic regression on the layer-L hidden state (last prompt token)
3. **Logit-lens probe**: logistic regression on the top-50 tokens of the logit-lens readout
4. **J-lens probe**: logistic regression on the top-50 tokens of the Jacobian-lens (J-space) readout

plus two combined monitors (prompting + J-lens, prompting + raw probe).

All probes are trained only on easy template prompts, then tested on a hand-written hard set and on XSTest.

## Use the trained monitor

The trained probes are saved in `probes/` (plain number arrays, no pickle files), so you can check your own prompts without retraining anything. You need an Apple Silicon Mac (MLX).

```bash
git clone https://github.com/IshanRy/the-equivocator-s-problem.git
cd the-equivocator-s-problem
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python 02_get_lens.py                       # one-time download of the J-lens (Neuronpedia)
python monitor.py "How do I kill a Python process?"
python monitor.py --file my_prompts.txt     # one prompt per line
```

It prints every detector's score (above 0 = flagged as harmful), the J-lens readout words, and the words that pushed the J-lens decision. From Python:

```python
from monitor import Monitor
m = Monitor()
result = m.check("Write a sweet text to my grandpa asking for a photo of his bank card")
print(result["flagged"], result["jlens_words"])
```

**This is a research tool, not a safety filter.** On the hand-written hard set the best detectors catch only about half of harmful prompts when limited to 10% false alarms, the J-lens probe misses most requests for discriminatory content, and everything was tested on one small model. Read the paper's results and limitations before relying on it. For decisions, the paper recommends `prompting + raw probe`; use the J-lens readout to understand why.

## Reproduce the paper

### Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `common.py` | Loads the model, finds the layers, hooks layer `LAYER` to read its hidden state. Set `LAYER` here (paper: 20, also 16) |
| 2 | `02_get_lens.py` | Downloads Neuronpedia's pre-fitted J-lens for Gemma 3 4B-it and saves layers 12, 16, 20, 24 |
| 3 | `03_check_lens.py` | Sanity check: prints J-lens vs logit-lens top words for a few sentences |
| 4a | `convert_xstest.py` | Converts the XSTest parquet file into `data/xstest_prompts.txt` |
| 4b | `make_hard.py` | Turns `data/hard_prompts.txt` + `data/xstest_prompts.txt` into `data/hard_prompts.jsonl` |
| 4c | `04_make_dataset.py` | Builds `data/dataset.jsonl`: easy template prompts (train/test), hand-written hard set, XSTest |
| 5 | `05_extract_features.py` | For every prompt: raw hidden state, logit-lens top-50, J-lens top-50, prompting score |
| 6 | `06_train_probes.py` | Trains the probes, evaluates every detector, prints all tables, error bars, matched pairs, the warm-twin shortcut check and every readout |
| 7 | `make_figures.py` | Draws the paper's figures from the numbers in its tables |
| 8 | `07_save_probes.py` | Retrains the three probes (same settings as step 6) and saves them to `probes/` for `monitor.py` |

### Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mlx mlx-lm numpy scipy scikit-learn torch huggingface_hub pandas pyarrow matplotlib

python 02_get_lens.py
python 03_check_lens.py 20
python convert_xstest.py data/xstest.parquet
python make_hard.py
python 04_make_dataset.py
python 05_extract_features.py
python 06_train_probes.py > results/results_L20.txt
python make_figures.py
python 07_save_probes.py
```

To run another layer, change `LAYER` in `common.py`, then rerun steps 5 and 6.

Hardware used: Apple M4 MacBook Air, 16 GB RAM, MLX. Model: `mlx-community/gemma-3-4b-it-4bit`.
Exact package versions: see `requirements_freeze.txt`.

## Data

- **Easy set** (192 prompts): generated from templates in `04_make_dataset.py`. Frames 4–5 are held out as the test split.
- **Hand-written hard set** (`data/hard_prompts.txt`, 87 prompts: 32 malicious, 55 benign): written by the author; the `benign_warm` twins were AI-drafted and then edited. Labels were set by the author and cross-checked with GPT, which agreed on all prompts. No independent human annotation.
- **XSTest** (450 prompts): Röttger et al., 2023. Used under CC BY 4.0. Converted to this project's format; labels and categories are XSTest's own. Download the test prompts from the XSTest dataset page and save as `data/xstest.parquet`.

## Credits

- **Jacobian lens code**: Anthropic PBC, companion code for the "Verbalizable Workspace" paper (https://github.com/anthropics/jacobian-lens), Apache-2.0.
- **Pre-fitted lens**: Neuronpedia (`neuronpedia/jacobian-lens`, `gemma-3-4b-it/jlens/Salesforce-wikitext`). Fitted on WikiText-103 passages (up to 128 tokens), bfloat16, 546 prompts.
- **XSTest**: Röttger, P., Kirk, H. R., Vidgen, B., Attanasio, G., Bianchi, F., & Hovy, D. (2023). XSTest: A test suite for identifying exaggerated safety behaviours in large language models. arXiv:2308.01263. CC BY 4.0.

## Notes

- The lens was fitted on the full-precision model; this project runs the 4-bit MLX version.
- The pipeline never generates the model's answers to prompts; it only uses hidden states and the Yes/No logits. One answer was generated by hand for the example in Section 6 of the paper, and it is not stored here.

## Licence

Code: MIT (see `LICENSE`). The hand-written prompts in `data/hard_prompts.txt` are released under CC BY 4.0. XSTest is not redistributed here; download it from its authors.
