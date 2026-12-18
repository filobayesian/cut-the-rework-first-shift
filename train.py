"""LoRA supervised fine-tuning. Only kit/data/*_train.jsonl is accessible here."""
import argparse
import math
import random
import time
from collections import Counter

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from accounting import MODEL, ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from features import encode, history_counts


def examples():
    tasks, cards, history = load_split(ROOT / "kit/data", "train")
    rows = []
    for arm in ("full", "off"):
        # The people view for "on" is identical to "full".
        evidence = {d: history_counts([view(h, arm, keep_answer=True) for h in hs], cards[d])
                    for d, hs in history.items()}
        for t in tasks:
            d = t["desk_id"]
            task = view(t, arm)
            esc, people, _ = shortlist(task, cards[d])
            target = t["answer"]["assigned"]
            if esc or not target or not set(target) <= {p["person_id"] for p in people}:
                continue
            rows.append((arm, task, people, evidence[d], target))
    return rows


def pairs(rows, rng=None):
    for arm, task, people, counts, target in rows:
        prompt, alias = encode(task, people, counts, rng=rng)
        yield prompt, " " + " ".join(sorted(alias[i] for i in target)), arm


def batches(rows, tok, batch, rng=None):
    data = list(pairs(rows, rng))
    if rng:
        rng.shuffle(data)
    data.sort(key=lambda row: len(row[1]))
    chunks = []
    for length in sorted(set(len(row[1]) for row in data)):
        group = [r for r in data if len(r[1]) == length]
        chunks.extend(group[i:i + batch] for i in range(0, len(group), batch))
    if rng:
        rng.shuffle(chunks)
    for chunk in chunks:
        # One digit per evidence count and one token per anonymised person.
        tokens = tok([p + y for p, y, _ in chunk], add_special_tokens=False, return_tensors="pt").input_ids
        k = len(chunk[0][1].split())
        assert tokens.shape[1] == 5 * (2 + k) + 1 + k
        yield tokens, k, [row[2] for row in chunk]


@torch.no_grad()
def validate(model, tok, rows, device, batch):
    # Teacher forcing is exact for greedy sequence match iff every token matches.
    model.eval()
    correct, total = Counter(), Counter()
    for tokens, k, arms in batches(rows, tok, batch):
        x = tokens.to(device)
        logits = model(input_ids=x[:, :-1], logits_to_keep=k, use_cache=False).logits
        matches = (logits.argmax(-1).cpu() == tokens[:, -k:]).all(1).tolist()
        for arm, ok in zip(arms, matches):
            total[arm] += 1
            correct[arm] += int(ok)
    model.train()
    return {arm: f"{correct[arm]}/{n}" for arm, n in total.items()}


def train(a, rec):
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    rows = examples()
    held = set(sorted({r[1]["desk_id"] for r in rows})[::5]) if a.holdout else set()
    check = [r for r in rows if r[1]["desk_id"] in held]
    fit = [r for r in rows if r[1]["desk_id"] not in held]
    print("held", sorted(held), "train", Counter(r[0] for r in fit), flush=True)
    rec.update(held_desks=sorted(held), examples=dict(Counter(r[0] for r in fit)))
    base = ROOT / ".local/qwen"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True)
    cfg = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj", "o_proj"])
    net = get_peft_model(net, cfg)
    net.peft_config["default"].base_model_name_or_path = MODEL
    net.to(a.device).train()
    net.print_trainable_parameters()
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total = sum(math.ceil(v / a.batch) for v in Counter(len(r[-1]) for r in fit).values()) * a.epochs
    rec.update(steps=0, parameters=sum(p.numel() for p in params))
    start = time.monotonic()
    for epoch in range(1, a.epochs + 1):
        loss_sum = 0.
        for index, (tokens, k, _) in enumerate(batches(fit, tok, a.batch, rng), 1):
            step = rec["steps"] + 1
            lr = a.lr * min(1, step / 8) * (0.6 + 0.4 * math.cos(math.pi * step / total))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            x = tokens.to(a.device)
            logits = net(input_ids=x[:, :-1], logits_to_keep=k, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), x[:, -k:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            loss_sum += loss.item()
            rec["steps"] = step
            if step <= 3 or step % 20 == 0:
                print(f"{time.monotonic()-start:.1f}s {step}/{total} loss {loss.item():.4f}", flush=True)
        metrics = validate(net, tok, check, a.device, a.batch) if check else {}
        rec.setdefault("epochs", []).append(dict(loss=loss_sum / index, holdout=metrics))
        print("epoch", epoch, rec["epochs"][-1], flush=True)
        net.save_pretrained(ROOT / ".local" / a.name / f"epoch-{epoch}", save_embedding_layers=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--gpu", default="Apple M4 Pro")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--seed", type=int, default=181226)
    args = ap.parse_args()
    with record("train", args.name, args.gpu, settings=vars(args)) as log:
        train(args, log)
