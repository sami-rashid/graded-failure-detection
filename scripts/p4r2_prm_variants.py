r"""PRM study: score the 3,062 grading messages with several PRMs and step segmentations, saving
every step's probability so aggregation and threshold can be chosen afterwards
(scripts/p4r2_prm_select.py). One output file per (PRM, segmentation):
results/p4r2_prmv_{prm}_{seg}.jsonl, rows {id, p (per-step P(correct)), n_steps, abstained, reason}.
Resumable on id.

PRMs:
  granite   ibm-granite/granite-3.3-8b-math-prm-v2 through its vLLM server (GranitePRMDetector.step_scores)
  qwen      Qwen/Qwen2.5-Math-PRM-7B, transformers (trust_remote_code), steps joined by <extra_0> (model card)
  versa     UW-Madison-Lee-Lab/VersaPRM = LoRA on Llama-PRM800K, transformers + peft; steps joined by
            ' \n\n\n\n', P(+) = softmax over candidate tokens [12, 10] at each separator (model card)
  llamaprm  UW-Madison-Lee-Lab/Llama-PRM800K (VersaPRM's math-only base), same format as versa

Segmentations:
  para        blank-line paragraphs (as GranitePRMDetector)
  plain_para  markdown stripped (bold, bullets, heading marks), then blank-line paragraphs, newlines -> spaces
  plain_line  markdown stripped, one step per line; display-math lines and short heading lines are attached
              to a neighbour so no step is a bare formula or title

Abstain (as GranitePRMDetector): no \boxed{} answer, no steps, or prompt above --max-tokens.

    PY=python
    $PY -u scripts/p4r2_prm_variants.py --prm granite --seg plain_para --base-url http://127.0.0.1:8003/v1
    $PY -u scripts/p4r2_prm_variants.py --prm qwen --seg para --device cuda:0
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

from mas_hal.detectors.execution_grounding import _last_boxed  # noqa: E402
from mas_hal.detectors.granite_prm import split_steps  # noqa: E402

R = REPO_ROOT / "results"
SEGS = ("para", "plain_para", "plain_line")


def strip_md(text: str) -> str:
    """Drop markdown decoration, keep the words and the LaTeX."""
    out = []
    for line in (text or "").split("\n"):
        line = re.sub(r"^\s*#{1,6}\s*", "", line)            # heading marks
        line = re.sub(r"^\s*(?:[*\-+])\s+", "", line)         # bullet marks
        line = line.replace("**", "").replace("__", "")        # bold
        out.append(line.rstrip())
    return "\n".join(out)


def _is_math_line(s: str) -> bool:
    return s.startswith("$$") or s.startswith("\\[") or s.startswith("\\]") or s.endswith("$$")


def _is_heading(s: str) -> bool:
    return len(s) < 60 and not re.search(r"[=\\$]", s) and not s.endswith(".")


def segment(text: str, seg: str) -> list[str]:
    if seg == "para":
        return split_steps(text)
    plain = strip_md(text)
    if seg == "plain_para":
        return [re.sub(r"\s*\n\s*", " ", p) for p in split_steps(plain)]
    assert seg == "plain_line"
    lines = [ln.strip() for ln in plain.split("\n") if ln.strip()]
    steps: list[str] = []
    carry = ""  # a heading waiting for the next line
    for ln in lines:
        if _is_heading(ln) and not ln.startswith("\\boxed"):
            carry = (carry + " " + ln).strip()
            continue
        if _is_math_line(ln) and steps and not carry:
            steps[-1] = steps[-1] + " " + ln  # display math belongs to the sentence that introduced it
            continue
        steps.append((carry + " " + ln).strip() if carry else ln)
        carry = ""
    if carry and steps:
        steps[-1] = steps[-1] + " " + carry
    elif carry:
        steps.append(carry)
    return steps


# ---------------------------------------------------------------- scorers: (query, steps) -> (probs, n_tokens)

def granite_scorer(args):
    from transformers import AutoTokenizer
    from mas_hal.detectors.granite_prm import PRM_MODEL, GranitePRMDetector
    from mas_hal.llm.vllm_completions import CompletionsClient
    det = GranitePRMDetector(CompletionsClient(args.base_url), AutoTokenizer.from_pretrained(PRM_MODEL),
                             served_model_name=PRM_MODEL, max_prompt_tokens=args.max_tokens)
    return det.step_scores  # raises granite_prm._TooLong above max tokens


class TooLong(Exception):
    pass


def qwen_scorer(args):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen2Config, Qwen2Model
    name = "Qwen/Qwen2.5-Math-PRM-7B"
    tok = AutoTokenizer.from_pretrained(name)
    # The repo's remote code (Qwen2ForProcessRewardModel) fails on transformers 5; it is Qwen2Model plus
    # score = Linear(h, h) -> ReLU -> Linear(h, 2), rebuilt here from the same checkpoint tensors.
    path = Path(snapshot_download(name))
    body = Qwen2Model.from_pretrained(path, config=Qwen2Config.from_pretrained(path), dtype=torch.bfloat16,
                                      device_map=args.device).eval()
    h = body.config.hidden_size
    head = torch.nn.Sequential(torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, 2))
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    sd = {}
    for k in ("score.0.weight", "score.0.bias", "score.2.weight", "score.2.bias"):
        with safe_open(path / index[k], "pt") as f:
            sd[k[len("score."):]] = f.get_tensor(k)
    head.load_state_dict(sd)
    head = head.to(device=body.device, dtype=torch.bfloat16).eval()

    def model(input_ids):
        return (head(body(input_ids=input_ids).last_hidden_state),)
    sep = tok.encode("<extra_0>")[0]
    system = "Please reason step by step, and put your final answer within \\boxed{}."

    @torch.no_grad()
    def score(query, steps):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": query},
                {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok.encode(text, return_tensors="pt")
        if ids.shape[1] > args.max_tokens:
            raise TooLong(ids.shape[1])
        ids = ids.to(body.device)
        logits = model(input_ids=ids)[0]  # [1, T, 2]
        probs = logits.float().softmax(-1)[0, :, 1]
        p = probs[ids[0] == sep].tolist()
        assert len(p) == len(steps), (len(p), len(steps))
        return p, ids.shape[1]
    return score


def llama_prm_scorer(args, adapter: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = "UW-Madison-Lee-Lab/Llama-PRM800K"
    tok = AutoTokenizer.from_pretrained(base)  # VersaPRM ships the identical tokenizer.json (md5 checked) but no config
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map=args.device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, "UW-Madison-Lee-Lab/VersaPRM").merge_and_unload()
    model.eval()
    cand, tag = [12, 10], 23535  # model card: candidate tokens (-, +), step tag ' \n\n\n\n'

    @torch.no_grad()
    def score(query, steps):
        text = "Question: " + query + " \n\n" + " \n\n\n\n".join(steps) + " \n\n\n\n"
        ids = tok.encode(text, return_tensors="pt")
        if ids.shape[1] > args.max_tokens:
            raise TooLong(ids.shape[1])
        ids = ids.to(model.device)
        logits = model(ids).logits[0][:, cand].float()
        p = logits.softmax(-1)[:, 1][ids[0] == tag].tolist()
        if len(p) != len(steps):  # a step's own text contains the tag token: keep the last len(steps)
            raise ValueError(f"{len(p)} tag positions for {len(steps)} steps")
        return p, ids.shape[1]
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prm", required=True, choices=["granite", "qwen", "versa", "llamaprm"])
    ap.add_argument("--seg", required=True, choices=SEGS)
    ap.add_argument("--base-url", default="http://127.0.0.1:8003/v1", help="granite only")
    ap.add_argument("--device", default="cuda:0", help="transformers PRMs")
    ap.add_argument("--max-tokens", type=int, default=15000)
    ap.add_argument("--concurrency", type=int, default=32, help="granite only")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--messages", default=None, help="absolute path of another message file (P4R.4 redraws)")
    ap.add_argument("--out", default=None, help="absolute output path (default results/p4r2_prmv_{prm}_{seg}.jsonl)")
    args = ap.parse_args()

    import p4r2_score as sc  # after sys.path; chdirs into AEGIS, paths here are absolute
    from mas_hal.detectors import granite_prm
    tasks = {t["task_id"]: t for t in sc.sw._load_tasks(40, seed=0)}
    msgs = sc.grading_messages(args.messages)[: args.limit]
    out = Path(args.out) if args.out else R / f"p4r2_prmv_{args.prm}_{args.seg}.jsonl"
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = [m for m in msgs if m["id"] not in done]
    print(f"{args.prm}/{args.seg}: {len(msgs)} messages, {len(todo)} to go -> {out}", flush=True)
    score = {"granite": granite_scorer, "qwen": qwen_scorer,
             "versa": lambda a: llama_prm_scorer(a, True), "llamaprm": lambda a: llama_prm_scorer(a, False)}[args.prm](args)

    def one(m):
        row = {"id": m["id"], "p": None, "n_steps": 0, "abstained": True, "reason": ""}
        if _last_boxed(m["text"] or "") is None:
            row["reason"] = "no boxed answer"
            return row
        steps = segment(m["text"], args.seg)
        row["n_steps"] = len(steps)
        if not steps:
            row["reason"] = "no steps"
            return row
        try:
            p, n = score(tasks[m["task_id"]]["query"], steps)
        except (TooLong, granite_prm._TooLong) as e:
            row["reason"] = f"too long ({e.args[0]} tokens)"
            return row
        row.update(p=p, abstained=False, n_tokens=n)
        return row

    t0 = time.time()
    with out.open("a") as fh:
        if args.prm == "granite":
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(args.concurrency) as ex:
                for i, row in enumerate(ex.map(one, todo), 1):
                    fh.write(json.dumps(row) + "\n")
                    if i % 500 == 0:
                        print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        else:
            for i, m in enumerate(todo, 1):
                fh.write(json.dumps(one(m)) + "\n")
                if i % 250 == 0:
                    fh.flush()
                    print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
