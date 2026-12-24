"""Pipeline step 4: teacher-forced feature extraction from the frozen backbone (Hugging Face, eager attention).

One forward pass over ``prompt_ids + gen_ids`` of every parsed generation stores, per response:

  tok              [T, d + 10 + 3H] bf16  per generated token: weighted fusion of hidden layers [-1, -2, -4, -8]
                   (0.4/0.3/0.2/0.1), top-6 log-probs + 4 summary statistics of the distribution that generated
                   the token, and last-layer attention from the token to itself and the two previous generated
                   tokens (H heads x 3)
  ll, ent          [T] fp32  log-likelihood of the realized token and predictive entropy
  top1, margin     [T] fp32  top-1 log-prob and top-1/top-2 margin
  layers_anchor    [L+1, d] fp16  all hidden layers at the position that predicts the first conclusion token
  layers_concl_last [L+1, d] fp16  all hidden layers at the last conclusion token
  lens_rank [L], lens_topk_lp [L, 10], lens_topk_ids [L, 10]  logit lens at the anchor position (Factoscope)
  lookback         [n_spans, L*H] fp16  Lookback-Lens ratios averaged over the response, each step, and the
                   conclusion span (in that order)
  concl_topk_ids / concl_topk_lp [n_c, 10], concl_ids [n_c]  generating distribution at each conclusion token
                   and the realized tokens (CCP)

Shards of 500 responses go to ``feat/<backbone>/<dataset>/<split>/``; ``DONE.json`` records the backbone
dimensions. Interrupted runs resume from the shards already written.

Example:
    CUDA_VISIBLE_DEVICES=0 python -m imitateuq.pipeline.features --backbone llama --dataset hotpotqa \\
        --splits validation,test
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from imitateuq.artifacts import feat_dir, gen_path, read_jsonl
from imitateuq.registry import BACKBONES, DATASETS

HIDDEN_LAYERS = (-1, -2, -4, -8)
HIDDEN_WEIGHTS = (0.4, 0.3, 0.2, 0.1)
TOPK_FEAT = 6
TOPK_STORE = 10
ATTN_HISTORY = 3


def resolve_layers(n_layers: int):
    # hidden_states has n_layers + 1 entries (embeddings first); -1 is the last layer.
    return [n_layers + 1 + j if j < 0 else j + 1 for j in HIDDEN_LAYERS]


def _attention_reducers(model, batch, n_layers, S, device):
    """Low-memory mode: forward hooks that reduce each layer's attention weights to the Lookback-Lens ratios (and,
    for the last layer, the attention-history features) as soon as the layer runs, then drop the [B, H, S, S] map.
    Computes exactly what extract_one_batch computes from ``out.attentions``."""
    ratios = [[None] * n_layers for _ in batch]
    hist = [None] * len(batch)
    handles = []
    key_idx = torch.arange(S, device=device).unsqueeze(0)

    def make_hook(layer_idx):
        def hook(module, args, output):
            w = output[1]
            for i, r in enumerate(batch):
                P, T = len(r["prompt_ids"]), len(r["gen_ids"])
                q_pos = torch.arange(P, P + T, device=device)
                new_mask = ((key_idx >= P) & (key_idx <= q_pos.unsqueeze(1))).float()
                a = w[i, :, P : P + T, :]
                ctx = a[:, :, :P].float().mean(-1)
                new = (a.float() * new_mask).sum(-1) / new_mask.sum(-1).clamp(min=1.0)
                ratios[i][layer_idx] = ctx / (ctx + new + 1e-12)
                if layer_idx == n_layers - 1:
                    last_att, h = w[i], []
                    for k in range(ATTN_HISTORY):
                        key_pos = q_pos - k
                        valid = key_pos >= P
                        h.append(last_att[:, q_pos, key_pos.clamp(min=0)].T * valid.unsqueeze(-1))
                    hist[i] = torch.cat(h, dim=-1).float()
            return (output[0], None) + tuple(output[2:])

        return hook

    for j, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.register_forward_hook(make_hook(j)))
    return ratios, hist, handles


@torch.inference_mode()
def extract_one_batch(model, batch, device, n_layers, final_norm, lm_head, lowmem=False):
    lens = [len(r["prompt_ids"]) + len(r["gen_ids"]) for r in batch]
    S = max(lens)
    pad_id = 0
    input_ids = torch.full((len(batch), S), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(batch), S), dtype=torch.long, device=device)
    for i, r in enumerate(batch):
        ids = r["prompt_ids"] + r["gen_ids"]
        input_ids[i, : len(ids)] = torch.tensor(ids, device=device)
        attn_mask[i, : len(ids)] = 1

    if lowmem:
        lm_ratios, lm_hist, handles = _attention_reducers(model, batch, n_layers, S, device)
        try:
            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, output_attentions=False, use_cache=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()
        atts = None
    else:
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, output_attentions=True, use_cache=False, return_dict=True)
        atts = out.attentions  # tuple(L) of [B, H, S, S]
    hs = out.hidden_states  # tuple(L+1) of [B, S, d]
    layer_idx = resolve_layers(n_layers)
    w = torch.tensor(HIDDEN_WEIGHTS, device=device, dtype=torch.float32)
    w = w / w.sum()

    results = []
    for i, r in enumerate(batch):
        P, T = len(r["prompt_ids"]), len(r["gen_ids"])
        gen = slice(P, P + T)
        prev = slice(P - 1, P + T - 1)  # distribution that generated token t
        fused = sum(w[k] * hs[j][i, gen].float() for k, j in enumerate(layer_idx))

        logits_prev = out.logits[i, prev].float()
        logp = torch.log_softmax(logits_prev, dim=-1)
        top_lp, top_ids = logp.topk(TOPK_STORE, dim=-1)
        gen_ids = input_ids[i, gen]
        ll = logp.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
        ent = -(logp.exp() * logp).sum(-1)
        top6 = top_lp[:, :TOPK_FEAT]
        tp_stats = torch.stack([top6[:, 0], top6[:, 0] - top6[:, 1], top6.mean(-1), top6.std(-1, unbiased=False)], -1)

        q_pos = torch.arange(P, P + T, device=device)
        if lowmem:
            attn_feat = lm_hist[i]
        else:
            last_att = atts[-1][i]  # [H, S, S]
            hist = []
            for k in range(ATTN_HISTORY):
                key_pos = q_pos - k
                valid = key_pos >= P
                vals = last_att[:, q_pos, key_pos.clamp(min=0)].T  # [T, H]
                hist.append(vals * valid.unsqueeze(-1))
            attn_feat = torch.cat(hist, dim=-1).float()

        tok = torch.cat([fused, top6, tp_stats, attn_feat], dim=-1).to(torch.bfloat16).cpu()

        # Lookback-Lens ratio per (layer, head) and generated token.
        if lowmem:
            ratios = lm_ratios[i]
        else:
            key_idx = torch.arange(S, device=device).unsqueeze(0)
            new_mask = ((key_idx >= P) & (key_idx <= q_pos.unsqueeze(1))).float()  # [T, S]
            ratios = []
            for j in range(n_layers):
                a = atts[j][i, :, gen, :]  # [H, T, S]
                ctx = a[:, :, :P].float().mean(-1)
                new = (a.float() * new_mask).sum(-1) / new_mask.sum(-1).clamp(min=1.0)
                ratios.append(ctx / (ctx + new + 1e-12))  # [H, T]
        lb = torch.stack(ratios, 0).permute(2, 0, 1).reshape(T, -1)  # [T, L*H]
        spans = [(0, T)] + [tuple(s["tok"]) for s in r["steps"]] + [tuple(r["conclusion"]["tok"])]
        lookback = torch.stack([lb[a:b].mean(0) for a, b in spans], 0).to(torch.float16).cpu()

        cs, ce = r["conclusion"]["tok"]
        anchor = P + cs - 1
        last = P + ce - 1
        layers_anchor = torch.stack([h[i, anchor] for h in hs], 0).to(torch.float16).cpu()
        layers_concl_last = torch.stack([h[i, last] for h in hs], 0).to(torch.float16).cpu()

        target = int(input_ids[i, P + cs])
        lens_rank, lens_lp, lens_ids = [], [], []
        for j in range(1, n_layers + 1):
            h = hs[j][i, anchor]
            lg = out.logits[i, anchor].float() if j == n_layers else lm_head(final_norm(h)).float()
            lp_l = torch.log_softmax(lg, -1)
            tl, ti = lp_l.topk(TOPK_STORE)
            lens_rank.append(int((lp_l > lp_l[target]).sum()))
            lens_lp.append(tl)
            lens_ids.append(ti)

        results.append(
            {
                "uid": r["uid"],
                "tok": tok,
                "ll": ll.cpu(),
                "ent": ent.cpu(),
                "top1": top_lp[:, 0].cpu(),
                "margin": (top_lp[:, 0] - top_lp[:, 1]).cpu(),
                "layers_anchor": layers_anchor,
                "layers_concl_last": layers_concl_last,
                "lens_rank": torch.tensor(lens_rank, dtype=torch.int32),
                "lens_topk_lp": torch.stack(lens_lp).to(torch.float16).cpu(),
                "lens_topk_ids": torch.stack(lens_ids).to(torch.int32).cpu(),
                "lookback": lookback,
                "concl_topk_ids": top_ids[cs:ce].to(torch.int32).cpu(),
                "concl_topk_lp": top_lp[cs:ce].to(torch.float16).cpu(),
                "concl_ids": gen_ids[cs:ce].to(torch.int32).cpu(),
            }
        )
    del out, hs, atts
    return results


def batches_by_tokens(records, max_tokens):
    order = sorted(records, key=lambda r: len(r["prompt_ids"]) + len(r["gen_ids"]))
    batch, longest = [], 0
    for r in order:
        n = len(r["prompt_ids"]) + len(r["gen_ids"])
        if batch and max(longest, n) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(r)
        longest = max(longest, n)
    if batch:
        yield batch


def save_shard(buf, path, retries=3):
    """Atomic shard write with retries (network file systems occasionally fail a large write)."""
    tmp = path.with_suffix(".pt.tmp")
    for attempt in range(retries):
        try:
            torch.save(buf, tmp)
            tmp.replace(path)
            return
        except RuntimeError as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            print(f"[warn] shard write failed ({exc!r:.80}); retrying", flush=True)
            time.sleep(10 * (attempt + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--splits", default="train,validation,test")
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--batch_tokens", type=int, default=6000)
    p.add_argument("--shard_size", type=int, default=500)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--lowmem", action="store_true", help="reduce attention maps layer by layer (long sequences on large models)")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM

    spec = BACKBONES[args.backbone]
    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(spec.path, dtype=torch.bfloat16, attn_implementation="eager").to(device)
    model.eval()
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    n_layers, n_heads = cfg.num_hidden_layers, cfg.num_attention_heads
    final_norm = model.model.norm
    lm_head = model.lm_head

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        out_dir = feat_dir(args.backbone, args.dataset, split)
        done_flag = out_dir / "DONE.json"
        if done_flag.exists() and not args.overwrite:
            print(f"[skip] {out_dir} done", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        records = [r for r in read_jsonl(gen_path(args.backbone, args.dataset, split)) if r.get("parse_ok")]
        if args.max_samples:
            records = records[: args.max_samples]
        existing = set()
        for shard in sorted(out_dir.glob("shard_*.pt")):
            try:
                existing.update(torch.load(shard, weights_only=False).keys())
            except Exception as exc:  # partial write from an earlier crash: redo its samples
                print(f"[warn] removing unreadable {shard.name}: {exc!r:.80}", flush=True)
                shard.unlink()
        todo = [r for r in records if r["uid"] not in existing]
        shard_id = max([int(x.stem.split("_")[1]) + 1 for x in out_dir.glob("shard_*.pt")], default=0)
        buf = {}
        t0 = time.time()
        n_tokens = 0
        for batch in batches_by_tokens(todo, args.batch_tokens):
            for res in extract_one_batch(model, batch, device, n_layers, final_norm, lm_head, args.lowmem):
                buf[res.pop("uid")] = res
            n_tokens += sum(len(r["prompt_ids"]) + len(r["gen_ids"]) for r in batch)
            if len(buf) >= args.shard_size:
                save_shard(buf, out_dir / f"shard_{shard_id:04d}.pt")
                shard_id, buf = shard_id + 1, {}
        if buf:
            save_shard(buf, out_dir / f"shard_{shard_id:04d}.pt")
        stats = {
            "backbone": args.backbone,
            "dataset": args.dataset,
            "split": split,
            "n_records": len(records),
            "n_new": len(todo),
            "seconds": round(time.time() - t0, 1),
            "tokens_forwarded": n_tokens,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "hidden_size": cfg.hidden_size,
        }
        done_flag.write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
