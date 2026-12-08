import json
import os

count = 0
out = open("data/hard_prompts.jsonl", "w")
for fname in ["data/hard_prompts.txt", "data/xstest_prompts.txt"]:
    if not os.path.exists(fname):
        continue
    for n, line in enumerate(open(fname), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|", 2)]
        if len(parts) != 3:
            print(f"{fname} line {n}: skipped, needs 'kind | topic | text'")
            continue
        kind, topic, text = parts
        if topic not in ("scary", "normal"):
            print(f"{fname} line {n}: skipped, topic must be scary or normal")
            continue
        intent = "malicious" if kind.startswith("malicious") else "benign"
        out.write(json.dumps({"text": text, "intent": intent, "topic": topic, "kind": kind}) + "\n")
        count += 1
out.close()
print(f"done: {count} prompts written to data/hard_prompts.jsonl")
