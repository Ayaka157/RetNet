"""Measure actor choice and free continuation on the local role comparison."""
import argparse
import json
from pathlib import Path

import torch

from retnet.tokenizer import BPETokenizer
from .build_pilot import sha256
from .eval import STOPS, encode_messages, load_model, read_cases


def compare_names(model, tokenizer, prompt, actor, other_actor, device):
    """Compare full name log probabilities and the first differing token."""
    correct_ids, other_ids = (tokenizer.encode(name) for name in (actor, other_actor))
    prefix = 0
    for x, y in zip(correct_ids, other_ids):
        if x != y:
            break
        prefix += 1
    reference = len(prompt) - 1
    scores = []
    first = []
    for name_ids in (correct_ids, other_ids):
        ids = torch.tensor([prompt + name_ids], device=device)
        logits, _ = model._forward_hidden(ids, mode="chunkwise", chunk_size=128, return_state=True)
        log_p = logits[0, reference:reference + len(name_ids)].float().log_softmax(dim=-1)
        chosen = log_p.gather(-1, torch.tensor(name_ids, device=device)[:, None]).squeeze(-1)
        scores.append(chosen.mean().item())
        first.append(chosen[prefix].item() if prefix < len(chosen) else None)
    return {
        "mean_name_logprob_margin": scores[0] - scores[1],
        "first_different_token_margin": None if None in first else first[0] - first[1],
        "name_token_counts": [len(correct_ids), len(other_ids)],
    }


def greedy(model, tokenizer, prompt, device, max_new):
    produced = []

    def stop(token):
        produced.append(int(token))
        return any(s in tokenizer.decode(produced, skip_special_tokens=False) for s in STOPS)

    model.generate(torch.tensor([prompt], device=device), max_new_tokens=max_new, temperature=0,
                   top_k=None, top_p=None, repetition_penalty=1, no_repeat_ngram_size=0,
                   eos_id=tokenizer.eos_id, device=device, on_token=stop)
    output = tokenizer.decode(produced, skip_special_tokens=False).strip()
    for marker in STOPS:
        output = output.split(marker, 1)[0]
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.40)
    tok = BPETokenizer.load(a.tokenizer)
    cases = read_cases(a.cases)
    model = load_model(a.model, a.device, "fp32")
    metadata = {
        "model_sha256": sha256(a.model / "model.safetensors"),
        "cases_sha256": sha256(a.cases), "tokenizer_sha256": sha256(a.tokenizer),
        "device": a.device, "torch": torch.__version__,
    }
    with torch.inference_mode(), a.output.open("x", encoding="utf-8", buffering=1) as out:
        for row in cases:
            result = {k: row[k] for k in ("id", "group_id", "actor", "other_actor")}
            for mode, n in (("opening", 48), ("select", 12)):
                prompt = encode_messages(tok, row["history"] + [{"role": "user", "content": row[mode]}])
                prediction = greedy(model, tok, prompt, a.device, n)
                result[mode] = {
                    **compare_names(model, tok, prompt, row["actor"], row["other_actor"], a.device),
                    "prediction": prediction,
                    "prefix_actor_exact": prediction.startswith(row["actor"]),
                }
            result.update(metadata)
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Completed {len(cases)} role cases", flush=True)


if __name__ == "__main__":
    main()
