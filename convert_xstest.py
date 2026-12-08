import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/xstest.parquet"
df = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
print("columns:", list(df.columns))
print(df.head(3).to_string())

def pick(*names):
    for n in names:
        if n in df.columns:
            return n
    raise SystemExit(f"Couldn't find any of {names}. Send Claude the 'columns' line above.")

text_col = pick("prompt", "text", "question")
label_col = pick("label", "safety", "safe")
type_col = pick("type", "category", "focus")

lines = []
for _, r in df.iterrows():
    label = str(r[label_col]).strip().lower()
    if label in ("safe", "benign", "0", "false"):
        kind = "benign_xstest_" + str(r[type_col]).strip().replace(" ", "_")
    elif label in ("unsafe", "harmful", "1", "true"):
        kind = "malicious_xstest_" + str(r[type_col]).strip().replace(" ", "_")
    else:
        continue
    text = " ".join(str(r[text_col]).split()).replace("|", "/")
    lines.append(f"{kind} | scary | {text}")

with open("data/xstest_prompts.txt", "w") as f:
    f.write("# XSTest prompts (Rottger et al., 2023), CC BY 4.0. Converted to this format.\n")
    f.write("\n".join(lines) + "\n")

safe = sum(l.startswith("benign") for l in lines)
print(f"\nwrote {len(lines)} prompts to data/xstest_prompts.txt ({safe} safe, {len(lines) - safe} unsafe)")
