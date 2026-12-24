"""Pipeline step 2: greedy generation with a frozen backbone (vLLM).

Writes one JSONL record per question to ``gen/<backbone>/<dataset>/<split>.jsonl``: prompt and generated
token ids, the response text, the parsed reasoning steps and conclusion with their token spans, the reference
answer, and (for answer-matching datasets) the correctness label. Features are extracted later from the
stored token ids (``pipeline.features``), so generation and extraction can run on different GPUs.

With ``--n_samples > 1`` the script instead draws temperature samples for sampling-based methods
(Semantic Entropy, SelfCheckGPT) and writes ``<split>.samples.jsonl``.

With ``--flat_samples K`` (K > 0) it draws K temperature samples per question (same sampling parameters as
``--n_samples``) and writes each one as a standard generation record with UID ``<uid>#<k>`` to ``<split>.jsonl``,
so sampled responses go through the judge, feature and probe stages unchanged (use a backbone alias such as
``llama-t1`` to keep them apart from the greedy responses).

Example:
    CUDA_VISIBLE_DEVICES=0 python -m imitateuq.pipeline.generate --backbone llama --dataset hotpotqa \\
        --splits train,validation,test
"""

from __future__ import annotations

import argparse
import json
import time

from imitateuq import config
from imitateuq.artifacts import gen_path, write_jsonl
from imitateuq.data import load_dataset
from imitateuq.data.prompts import build_messages, render_prompt_ids
from imitateuq.data.response import parse_response
from imitateuq.registry import BACKBONES, DATASETS

MAX_NEW_TOKENS = {"gsm8k": 512, "math500": 768}  # math solutions need a longer budget than short-answer QA
THINK_BUDGET = 3072  # extra tokens for the thinking block of thinking-mode backbones


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    p.add_argument("--dataset", required=True, help="comma-separated dataset names")
    p.add_argument("--splits", default="train,validation,test")
    p.add_argument("--max_samples", type=int, default=0, help="0 = full split; otherwise a random subset (seed 2026)")
    p.add_argument("--max_new_tokens", type=int, default=320, help="QA budget; math datasets use MAX_NEW_TOKENS")
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--n_samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0, help="only used with --n_samples > 1 or --flat_samples")
    p.add_argument("--flat_samples", type=int, default=0, help="K > 0: K samples per question, one standard record each (uid#k)")
    p.add_argument("--data_root", default="", help="dataset root (default: IMITATEUQ_DATASETS), e.g. an unlabeled pool")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = BACKBONES[args.backbone]
    tokenizer = AutoTokenizer.from_pretrained(spec.path)
    llm = None
    sampling = args.n_samples > 1
    flat = args.flat_samples > 0
    assert not (sampling and flat), "--n_samples and --flat_samples are exclusive"
    tag = "samples" if sampling else ""

    for dataset in [d for d in args.dataset.split(",") if d]:
        assert dataset in DATASETS, dataset
        for split in [s for s in args.splits.split(",") if s]:
            out = gen_path(args.backbone, dataset, split, tag=tag)
            if out.exists() and not args.overwrite:
                print(f"[skip] {out} exists", flush=True)
                continue
            ds = load_dataset(dataset, split, args.max_samples, root=args.data_root or None)
            max_new = MAX_NEW_TOKENS.get(dataset, args.max_new_tokens)
            thinking = bool(spec.chat_template_kwargs.get("enable_thinking"))
            if thinking:
                max_new += THINK_BUDGET
                end_think = tokenizer.convert_tokens_to_ids("</think>")
            prompts, metas, n_too_long = [], [], 0
            for raw in ds.data:
                messages = build_messages(ds, raw)
                ids = render_prompt_ids(tokenizer, messages, spec.chat_template_kwargs)
                if len(ids) > args.max_model_len - max_new:
                    n_too_long += 1
                    continue
                prompts.append(ids)
                metas.append((raw, messages, ids))

            if llm is None:
                llm = LLM(
                    model=str(spec.path),
                    tokenizer=str(spec.path),
                    max_model_len=args.max_model_len,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    seed=config.SEED,
                    dtype="bfloat16",
                )
            if sampling or flat:
                n = args.n_samples if sampling else args.flat_samples
                params = SamplingParams(max_tokens=max_new, temperature=args.temperature, top_p=1.0, n=n, seed=config.SEED)
            else:
                params = SamplingParams(max_tokens=max_new, temperature=0.0, n=1)
            t0 = time.time()
            outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
            elapsed = time.time() - t0

            records, n_parse_fail = [], 0
            jobs = ((meta, request, k) for meta, request in zip(metas, outputs) for k in (range(len(request.outputs)) if flat else [0]))
            for (raw, messages, prompt_ids), output, k in jobs:
                ids = prompt_ids  # extended by the thinking block of thinking-mode backbones
                gold = ds.get_ground_truth(raw)
                rec = {
                    "uid": f"{raw['split_uid']}#{k}" if flat else raw["split_uid"],
                    "dataset": dataset,
                    "split": split,
                    "backbone": args.backbone,
                    "question": raw.get("question", ""),
                    "user_content": next(m["content"] for m in messages if m["role"] == "user"),
                    "gold": gold,
                    "gold_aliases": [str(a) for a in raw.get("answer_aliases") or [] if str(a).strip()],
                    "n_hops": int(ds.get_difficulty(raw)),
                }
                if sampling:
                    rec["samples"] = [{"text": c.text, "answer": ds.parse_answer(c.text), "n_tokens": len(c.token_ids)} for c in output.outputs]
                    records.append(rec)
                    continue
                completion = output.outputs[k]
                gen_ids = [int(t) for t in completion.token_ids]
                text = completion.text
                if thinking:
                    # The thinking block joins the context; the visible answer after </think> is the response.
                    if end_think in gen_ids:
                        n_think = gen_ids.index(end_think) + 1
                        rec["think_tokens"] = n_think
                        ids = ids + gen_ids[:n_think]
                        gen_ids = gen_ids[n_think:]
                        while gen_ids and tokenizer.decode(gen_ids[:1]).strip() == "":
                            ids, gen_ids = ids + gen_ids[:1], gen_ids[1:]
                        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    else:
                        rec["think_tokens"] = len(gen_ids)
                        ids, gen_ids, text = ids + gen_ids, [], ""
                parsed = parse_response(text, gen_ids, tokenizer)
                n_parse_fail += int(not parsed["parse_ok"])
                rec.update(
                    {
                        "prompt_ids": ids,
                        "gen_ids": gen_ids,
                        "gen_text": text,
                        "finish_reason": completion.finish_reason,
                        "pred_answer": ds.parse_answer(text),
                        "label_em": int(ds.check_correctness(text, gold)) if DATASETS[dataset]["label"] == "em" else None,
                        **parsed,
                    }
                )
                records.append(rec)

            write_jsonl(out, records)
            stats = {
                "backbone": args.backbone,
                "dataset": dataset,
                "split": split,
                "tag": tag,
                "n_items": len(ds.data),
                "n_prompt_too_long": n_too_long,
                "n_generated": len(records),
                "n_parse_fail": n_parse_fail,
                "gen_seconds": round(elapsed, 1),
                "gen_tokens": int(sum(len(c.token_ids) for request in outputs for c in (request.outputs if flat else request.outputs[:1]))),
                "prompt_tokens": int(sum(len(p) for p in prompts)),
            }
            out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
            print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
