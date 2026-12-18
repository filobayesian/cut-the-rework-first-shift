"""Learn from approved sets on the official train split. No dev files are read."""
import argparse
from collections import Counter, defaultdict
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from accounting import MODEL, ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from features import encode, observed_ranks

# Validation in the pilot uses whole desks, not other requests on a training desk.
HOLDOUT = {"D001", "D005", "D010", "D013", "D021", "D023", "D033", "D035"}


def examples(arms):
    tasks, cards, history = load_split(ROOT / "kit/data", "train")
    rows = []
    for arm in arms:
        past = {d: observed_ranks([view(h, arm, keep_answer=True) for h in hs], cards[d])
                for d, hs in history.items()}
        for t in tasks:
            d = t["desk_id"]
            q = view(t, arm)
            escalation, people, _ = shortlist(q, cards[d])
            target = t["answer"]["assigned"]
            if escalation or not target or not set(target) <= {p["person_id"] for p in people}:
                continue
            rows.append((arm, q, people, past[d], target))
    return rows


def batches(rows, tok, batch_size, rng=None, shorten=0.0):
    """Left-pad similarly sized prompts with the same number of targets."""
    groups = defaultdict(list)
    for arm, task, people, past, target in rows:
        if rng and shorten and len(past) > 3 and rng.random() < shorten:
            past = rng.sample(past, rng.randint(3, len(past) - 1))
        prompt, alias = encode(task, people, past, rng=rng)
        labels = [alias[pid] for pid in target]
        if rng:
            rng.shuffle(labels)
        k = len(labels)
        answer = " " + " ".join(labels)
        ids = tok.encode(prompt + answer, add_special_tokens=False)
        assert tok.decode(ids[-k:]) == answer
        groups[k].append((ids, arm))

    chunks = []
    for k, group in sorted(groups.items()):
        if rng:
            rng.shuffle(group)
        group.sort(key=lambda row: len(row[0]) // 12)
        for i in range(0, len(group), batch_size):
            items = group[i:i+batch_size]
            width = math.ceil(max(len(ids) for ids, _ in items) / 8) * 8
            padded = [[tok.pad_token_id] * (width - len(ids)) + ids for ids, _ in items]
            chunks.append((k, padded, [arm for _, arm in items]))
    if rng:
        rng.shuffle(chunks)
    return chunks


def loss_remaining(logits, target):
    """At position i, reward probability mass on *any* unconsumed approved ID.

    For example, given the shuffled teacher prefix B from the set A B C, both
    A and C are correct next tokens. Repeating B receives no credit.
    """
    k = target.shape[1]
    scores = logits.float()
    approved = scores.gather(-1, target[:, None, :].expand(-1, k, -1))
    index = torch.arange(k, device=scores.device)
    consumed = index[None, :] < index[:, None]
    remaining = approved.masked_fill(consumed, -torch.inf).logsumexp(-1)
    return (scores.logsumexp(-1) - remaining).mean()


def forward(model, x, tok, k):
    mask = x.ne(tok.pad_token_id).long()
    return model(input_ids=x, attention_mask=mask, logits_to_keep=k, use_cache=False).logits


@torch.inference_mode()
def validate(model, tok, rows, args):
    """Autoregressive greedy decoding. No teacher tokens and no Maya fallback."""
    model.eval()
    correct, total = Counter(), Counter()
    for k, padded, arms in batches(rows, tok, args.batch):
        x = torch.tensor(padded, device=args.device)
        ids = x[:, :-k]
        for _ in range(k):
            logits = forward(model, ids, tok, 1)
            ids = torch.cat((ids, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
        predictions = ids[:, -k:].cpu().tolist()
        for pred, seq, arm in zip(predictions, padded, arms, strict=True):
            total[arm] += 1
            correct[arm] += int(sorted(pred) == sorted(seq[-k:]))
    model.train()
    return {arm: f"{correct[arm]}/{n}" for arm, n in total.items()}


def train(args, rec):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = examples(args.arms)
    held = HOLDOUT if args.holdout else set()
    check = [r for r in rows if r[1]["desk_id"] in held]
    fit = [r for r in rows if r[1]["desk_id"] not in held]
    rec.update(held_desks=sorted(held), examples=dict(Counter(r[0] for r in fit)))
    print("Held out", sorted(held), "Training", rec["examples"], flush=True)

    base = ROOT / ".local/qwen"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                                              attn_implementation="sdpa", local_files_only=True)
    cfg = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj", "o_proj"])
    net = get_peft_model(net, cfg)
    net.peft_config["default"].base_model_name_or_path = MODEL
    net.to(args.device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = len(batches(fit, tok, args.batch)) * args.epochs
    rec.update(steps=0, parameters=sum(p.numel() for p in params))
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        data = batches(fit, tok, args.batch, rng, args.shorten)
        for k, padded, _ in data:
            step = rec["steps"] + 1
            lr = args.lr * min(1, step / 8) * (0.6 + 0.4 * math.cos(math.pi * step / total))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            x = torch.tensor(padded, device=args.device)
            loss = loss_remaining(forward(net, x[:, :-1], tok, k), x[:, -k:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            loss_sum += loss.item()
            rec["steps"] = step
            if step <= 3 or step % 20 == 0:
                print(f"{time.monotonic()-start:.1f}s {step}/{total} loss {loss.item():.5f}", flush=True)
        scores = validate(net, tok, check, args) if check else {}
        rec.setdefault("epochs", []).append(dict(loss=round(loss_sum / len(data), 6), validation=scores))
        print("Epoch", epoch, rec["epochs"][-1], flush=True)
        net.save_pretrained(ROOT / ".local" / args.name / f"epoch-{epoch}", save_embedding_layers=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--gpu", default="Apple M4 Pro")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=["full", "off"], default=["full", "off"])
    ap.add_argument("--shorten", type=float, default=0.0, help="Probability of sampling a shorter history")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--seed", type=int, default=181226)
    args = ap.parse_args()
    with record("train", args.name, args.gpu, settings=vars(args)) as log:
        train(args, log)
