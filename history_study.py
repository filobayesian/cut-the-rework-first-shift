"""Stress-test an earlier adapter on the eight training desks excluded from its fit.

With zero draws this checks each non-escalated request against the supplied history.
Otherwise use only requests with a real choice and rotate other train examples into
the history. Each pair of prompts shares a query and the same 12 available records.
No development or hidden data. No updates to any weights.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from string import ascii_lowercase

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from features import observed_ranks, encode
from retrieval import select
from train import HOLDOUT, forward


def prompts(seed, draws):
    tasks, desks, history = load_split(ROOT / "kit/data", "train")
    rng = Random(seed)
    for d in sorted(HOLDOUT):
        requests = [t for t in tasks if t["desk_id"] == d]
        pool = history[d] + requests
        assert len({t["task_id"] for t in pool}) == len(pool)
        card = desks[d]
        for item in requests:
            q = view(item)
            escalation, people, backup = shortlist(q, card)
            k = q["request"]["headcount"]
            if escalation or (draws and len(people) <= k):
                continue
            others = [r for r in pool if r["task_id"] != q["task_id"]]
            for i in range(draws or 1):
                past = rng.sample(others, 12) if draws else history[d]
                assert all(r["task_id"] != q["task_id"] for r in past)
                for name, chosen in (("all", past), ("balanced", select(past, card))):
                    ranks = observed_ranks(chosen, card)
                    prompt, alias = encode(q, people, ranks)
                    # Evaluation metadata. Only prompt and k go to the model.
                    compatible = sum(
                        all(row[j] == ascii_lowercase[: len(row[j])] for row in ranks) for j in range(5)
                    )
                    yield dict(
                        tid=q["task_id"],
                        trial=i,
                        method=name,
                        prompt=prompt,
                        k=k,
                        expected=sorted(alias[x] for x in item["answer"]["assigned"]),
                        backup=sorted(alias[x["person_id"]] for x in backup),
                        valid=set(alias.values()),
                        size=len(ranks),
                        compatible=compatible,
                    )


def score(records, row, output, tokens, totals):
    k, name = row["k"], row["method"]
    legal = len(output) == len(set(output)) == k and set(output) <= row["valid"]
    ok = (output if legal else row["backup"]) == row["expected"]
    many = row["compatible"] > 1
    counts = totals[name]
    counts["cases"] += 1
    counts["correct"] += ok
    counts["valid"] += legal
    counts["tokens"] += tokens
    counts["multiple"] += many
    counts["miss_multiple"] += not ok and many
    counts["miss_unique"] += not ok and not many
    records[row["tid"], row["trial"]][name] = (ok, row["compatible"], row["size"])


@torch.inference_mode()
def study(args, rec):
    ref = json.loads((ROOT / "runs/pilot.json").read_text())
    digest = sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if digest != ref["adapter_sha256"] or set(ref["held_desks"]) != HOLDOUT:
        raise ValueError("This comparison requires the original 28-desk pilot")
    folder = ROOT / ".local/qwen"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16, local_files_only=True)
    net = PeftModel.from_pretrained(base, args.adapter, local_files_only=True)
    net = net.to(device="mps", dtype=torch.float16).eval()

    # Share a prediction only for identical token sequences and headcounts.
    calls = defaultdict(list)
    for row in prompts(args.seed, args.draws):
        seq = tok.encode(row.pop("prompt"), add_special_tokens=False)
        calls[row["k"], tuple(seq)].append(row)
    print("Distinct prompts and headcounts", len(calls), flush=True)
    records, totals = defaultdict(dict), defaultdict(Counter)
    tokens = 0
    for k in sorted({k for k, _ in calls}):
        group = sorted([s for j, s in calls if j == k], key=len)
        for i in range(0, len(group), 24):
            batch = group[i : i + 24]
            width = 8 * ((max(map(len, batch)) + 7) // 8)
            x = torch.tensor(
                [[tok.pad_token_id] * (width - len(s)) + list(s) for s in batch], device="mps"
            )
            for _ in range(k):
                y = forward(net, x, tok, 1)
                x = torch.cat([x, y[:, 0].topk(2, dim=-1).indices[:, :1]], dim=1)
            for reply, seq in zip(x[:, -k:].cpu().tolist(), batch, strict=True):
                output = sorted(tok.decode(reply).split())
                tokens += len(seq) + k
                for row in calls[k, seq]:
                    score(records, row, output, len(seq) + k, totals)
        print("Finished headcount", k, flush=True)

    errors = []
    for (query, trial), methods in sorted(records.items()):
        old = methods["all"][0]
        for name, (ok, _, _) in methods.items():
            totals[name]["new_errors"] += old and not ok
            totals[name]["rescued"] += ok and not old
        if not all(values[0] for values in methods.values()):
            errors.append(dict(query=query, view=trial, methods=methods))
    assert all(r["cases"] == len(records) for r in totals.values())
    rec.update(unique_sequences=len(calls), tokens=tokens, views=len(records), pilot_sha256=digest)
    return dict(seed=args.seed, draws=args.draws, pilot_sha256=digest, summary=totals, errors=errors)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=110307)
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--adapter", type=Path, default=ROOT / "studies/pilot")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.draws < 0:
        parser.error("Draws must be nonnegative")
    name = "pilot-rotations" if args.draws else "pilot-retrieval"
    with record(
        "eval",
        name,
        "Apple M4 Pro",
        seed=args.seed,
        draws=args.draws,
        split="train",
        pilot_holdout=True,
        precision="float16",
    ) as log:
        result = study(args, log)
        print(json.dumps(result["summary"], indent=2))
        path = args.output or ROOT / ".local" / (name + ".json")
        path.write_text(json.dumps(result, indent=2) + "\n")
