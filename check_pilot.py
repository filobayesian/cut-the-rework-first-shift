"""Replay the rank-table pilot on the eight training desks held out of its fit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from features import encode, observed_ranks
from train import HOLDOUT, forward

VARIANTS = {"full": 12, "renamed": 12, "shuffled": 12, "six": 6, "three": 3, "zero": 0}


def examples():
    tasks, cards, history = load_split(ROOT / "kit/data", "train")
    rng = random.Random(101024)
    for d in sorted(HOLDOUT):
        card = cards[d]
        past = {n: observed_ranks(history[d][:n], card) for n in set(VARIANTS.values())}
        for task in tasks:
            if task["desk_id"] != d or task["answer"]["escalate"]:
                continue
            q = view(task)
            _, people, _ = shortlist(q, card)
            for name, depth in VARIANTS.items():
                args = {"rng": rng} if name == "shuffled" else {}
                prompt, alias = encode(q, people, past[depth], **args)
                if name == "renamed":
                    ids = [p["person_id"] for p in people]
                    rng.shuffle(ids)
                    renamed = dict(zip(ids, sorted(alias.values())))
                    prompt = prompt.translate(str.maketrans({alias[p]: renamed[p] for p in ids}))
                    alias = renamed
                target = sorted(alias[p] for p in task["answer"]["assigned"])
                yield name, prompt, target, set(alias.values())


@torch.inference_mode()
def check(path):
    tok = AutoTokenizer.from_pretrained(ROOT / ".local/qwen", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / ".local/qwen", dtype=torch.float16, local_files_only=True)
    model = PeftModel.from_pretrained(model, path, local_files_only=True).to(device="mps", dtype=torch.float16)
    model.eval()
    groups = {}
    for name, prompt, target, valid in examples():
        ids = tok.encode(prompt, add_special_tokens=False)
        groups.setdefault(len(target), []).append((ids, name, target, valid))
    results = {name: Counter() for name in VARIANTS}
    for k, group in groups.items():
        group.sort(key=lambda row: len(row[0]))
        for i in range(0, len(group), 24):
            batch = group[i:i+24]
            width = ((max(len(r[0]) for r in batch) + 7) // 8) * 8
            ids = torch.tensor([[tok.pad_token_id] * (width-len(r[0])) + r[0] for r in batch], device="mps")
            for _ in range(k):
                logits = forward(model, ids, tok, 1)
                ids = torch.cat((ids, logits[:, 0].topk(2, dim=-1).indices[:, :1]), dim=1)
            for reply, (_, name, target, valid) in zip(ids[:, -k:].cpu().tolist(), batch, strict=True):
                decoded = tok.decode(reply).split()
                ok = sorted(decoded) == target
                z = results[name]
                z["cases"] += 1
                z["correct"] += int(ok)
                z["invalid"] += int(len(set(decoded)) != k or not set(decoded) <= valid)
                z["decisions"] += int(k < len(valid))
                z["correct_choice"] += int(ok and k < len(valid))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=ROOT / ".local/pilot-ranks/epoch-4")
    args = parser.parse_args()
    with record("eval", "pilot-replay", "Apple M4 Pro", split="train", precision="float16") as rec:
        result = check(args.adapter)
        rec["sequences"] = sum(v["cases"] for v in result.values())
        print(json.dumps(result, indent=2))
        reference = json.loads((ROOT / "runs/pilot.json").read_text())
        digest = hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if digest == reference["adapter_sha256"] and result != reference["results"]:
            raise AssertionError("Pilot replay differs from the recorded results")
