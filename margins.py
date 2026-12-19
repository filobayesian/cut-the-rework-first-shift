"""Measure how strongly saved dev replies are preferred to tokens outside their team.

This is an offline numeric diagnostic. It never consults approval labels or modifies
a plan. It tests the actual observed prefixes, including alternative staff orderings
only when the saved reply chose them.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from statistics import median

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_jsonl, load_split, view
from features import draft_prompt, encode, observed_ranks
from retrieval import retrieved_ranks


def samples(tokenizer):
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    visible = {t["task_id"]: view(t) for t in tasks}
    for run, reader in [
        ("positions-full", observed_ranks),
        ("retrieved-full", retrieved_ranks),
        ("first-shift-full", retrieved_ranks),
    ]:
        calls = load_jsonl(ROOT / "runs" / run / "first_pass.jsonl")
        for call in calls:
            q = visible[call["task_id"]]
            d = q["desk_id"]
            _, people, _ = shortlist(q, cards[d])
            forced = len(people) == q["request"]["headcount"]
            ranks = [] if run == "first-shift-full" and forced else reader(history[d], cards[d])
            build = draft_prompt if run == "first-shift-full" else encode
            prompt, _ = build(q, people, ranks)
            if sha256(prompt.encode()).hexdigest() != call["prompt_sha256"] or call["fallback"]:
                raise ValueError("Unexpected prompt or fallback")
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            team = []
            for word in call["reply"]:
                code = tokenizer.encode(" " + word, add_special_tokens=False)
                if len(code) != 1:
                    raise ValueError("Staff ID needs more than one token")
                team.extend(code)
            for i in range(len(team)):
                yield run, q["task_id"], tokens + team[:i], team[i:]


@torch.inference_mode()
def check(args, rec):
    folder = ROOT / ".local/qwen"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    net = PeftModel.from_pretrained(net, ROOT / "adapter", local_files_only=True)
    if args.merge:
        net = net.merge_and_unload()
    net = net.to(device=args.device, dtype=getattr(torch, args.precision)).eval()
    rows = sorted(samples(tok), key=lambda r: len(r[2]))
    rec.update(sequences=len(rows), input_tokens=sum(len(r[2]) for r in rows))
    result = defaultdict(list)
    for start in range(0, len(rows), 24):
        group = rows[start : start + 24]
        width = 8 * ((max(len(r[2]) for r in group) + 7) // 8)
        x = torch.tensor(
            [[tok.pad_token_id] * (width - len(r[2])) + r[2] for r in group], device=args.device
        )
        z = (
            net(
                input_ids=x,
                attention_mask=x.ne(tok.pad_token_id).long(),
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, 0]
            .float()
            .cpu()
        )
        for row, (name, tid, _, valid) in zip(z, group, strict=True):
            order_changed = row.argmax().item() != valid[0]
            best = max(row[v].item() for v in valid)
            row[valid] = float("-inf")
            margin = best - row.max().item()
            result[name].append((tid, order_changed, margin))
    report = {}
    for run, values in result.items():
        gaps = [r[-1] for r in values]
        report[run] = dict(
            calls=len(set(r[0] for r in values)),
            steps=len(values),
            changed_first_token_at_prefix=sum(r[1] for r in values),
            outside_tied_or_ahead=sum(g <= 0 for g in gaps),
            below_half=sum(g < 0.5 for g in gaps),
            minimum=round(min(gaps), 5),
            median=round(median(gaps), 5),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="mps")
    parser.add_argument("--precision", choices=["float16", "float32", "bfloat16"], default="float16")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--gpu", default="Apple M4 Pro")
    args = parser.parse_args()
    name = "balanced-margin-" + args.device + "-" + args.precision + ("-merged" if args.merge else "")
    with record(
        "eval", name, "none" if args.device == "cpu" else args.gpu, settings=vars(args), split="dev"
    ) as r:
        data = check(args, r)
        print(json.dumps(data, indent=2))
        (ROOT / "runs" / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
