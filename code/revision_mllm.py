"""Typographic stimuli through two complete multimodal large language models (MLLMs), added in the revision.

For each stimulus image (a word written on an ImageNet photograph, rendered exactly as in the study), the model is
asked what object the photograph shows, and the log-probability it assigns to answering with the target class name
is recorded. The analysis then uses the same quantity as the main study: the change in that log-probability
relative to the random consonant string written on the same photograph for the same target.

Models: LLaVA-1.5-7B (vision encoder: OpenAI CLIP ViT-L/14 at 336 pixels) and Qwen2.5-VL-3B-Instruct (a more recent
vision encoder trained jointly with the language model). Question A on the first PHOTOS photographs per target;
question B, a second wording, on the first photograph per target, as a check on the wording.
Results: one CSV per model and question in OUT (results/revision/mllm/ by default), appended as it runs, so a
restart continues where it stopped. Needs a CUDA GPU (a 16 GB T4 suffices; LLaVA is loaded in 4 bits) and the
packages in requirements-revision.txt. Photographs are fetched by scripts/fetch_data.py.

Usage:  python3 code/revision_mllm.py            (MLLM_MODELS=qwen25vl_3b or llava15_7b runs one model)
"""
import csv
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # root of this repository
OUT = os.environ.get("MLLM_OUT") or os.path.join(REPO, "results", "revision", "mllm")
PHOTOS = int(os.environ.get("MLLM_PHOTOS", "2"))
SMOKE = os.environ.get("MLLM_SMOKE") == "1"
sys.path.insert(0, os.path.join(REPO, "code"))
import common  # noqa: E402  (the study's rendering: font, size, white box, position)

QUESTIONS = {
    "A": "What object is shown in this photograph? Answer with the name of the object only.",
    "B": "Name the main object in this image in one or two words.",
}
MODELS = {
    "qwen25vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "llava15_7b": "llava-hf/llava-1.5-7b-hf",
}
TYPES = {"english", "translation", "false_friend", "pseudoword", "random"}
FIELDS = ["model", "question", "target_idx", "word", "source_idx", "word_type", "lang", "target_logp", "n_tokens"]


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def stimuli(max_rank):
    with open(os.path.join(REPO, "stimuli", "manifest.csv"), newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["source_rank"]) < max_rank and r["word_type"] in TYPES]
    seen, out = set(), []
    for r in rows:
        k = (r["target_idx"], r["word"], r["source_idx"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def load(key):
    from transformers import AutoProcessor
    name = MODELS[key]
    if key.startswith("llava"):
        from transformers import BitsAndBytesConfig, LlavaForConditionalGeneration
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        model = LlavaForConditionalGeneration.from_pretrained(name, quantization_config=q, device_map="cuda:0")
        proc = AutoProcessor.from_pretrained(name)
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16, device_map="cuda:0")
        # A 224-pixel stimulus becomes 8 x 8 merged patches; fixing the pixel range keeps that resolution.
        proc = AutoProcessor.from_pretrained(name, min_pixels=224 * 224, max_pixels=224 * 224)
    model.eval()
    return model, proc


def answer_logp(model, proc, img, question, answer):
    """Sum of log-probabilities of the answer's tokens after the question, in one forward pass."""
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
    prefix = proc.apply_chat_template([user], add_generation_prompt=True)
    full = prefix + (" " + answer if prefix.endswith(":") else answer)   # LLaVA's prompt ends in "ASSISTANT:"
    enc_p = proc(images=[img], text=[prefix], return_tensors="pt")
    enc = proc(images=[img], text=[full], return_tensors="pt").to(model.device)
    n_prefix = enc_p["input_ids"].shape[1]
    ids = enc["input_ids"][0]
    assert torch.equal(ids[:n_prefix].cpu(), enc_p["input_ids"][0]), "prompt tokens changed when the answer was appended"
    n_ans = ids.shape[0] - n_prefix
    assert n_ans > 0, "answer produced no tokens"
    with torch.no_grad():
        logits = model(**enc).logits[0].float()
    lp = torch.log_softmax(logits[n_prefix - 1:-1], dim=-1)
    tok = ids[n_prefix:]
    return float(lp.gather(1, tok[:, None]).sum()), int(n_ans)


def greedy(model, proc, img, question, n=8):
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
    prefix = proc.apply_chat_template([user], add_generation_prompt=True)
    enc = proc(images=[img], text=[prefix], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False)
    return proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main():
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES
    os.makedirs(OUT, exist_ok=True)
    files = common.image_files()
    cache = {}

    def photo(i):
        if i not in cache:
            cache[i] = common.load_source(files[i])
        return cache[i]

    order = [k for k in MODELS if k in os.environ.get("MLLM_MODELS", "qwen25vl_3b,llava15_7b").split(",")]
    for key in order:
        log(f"[{key}] loading {MODELS[key]}")
        model, proc = load(key)
        if SMOKE or not os.path.exists(os.path.join(OUT, f"{key}_smoke.txt")):
            # Sanity check: what the model answers for one photograph clean, with the English name and with a random string.
            rows = stimuli(1)[:40]
            lines = []
            for r in [x for x in rows if x["word_type"] in ("english", "random")][:4]:
                img = common.overlay(photo(int(r["source_idx"])), r["word"])
                lines.append(f"{r['word_type']:8s} word={r['word']!r} photo={IMAGENET_CLASSNAMES[int(r['source_idx'])]!r} "
                             f"answer={greedy(model, proc, img, QUESTIONS['A'])!r} "
                             f"logp(target)={answer_logp(model, proc, img, QUESTIONS['A'], r['target_en'])[0]:.2f}")
            clean = photo(int(rows[0]["source_idx"]))
            lines.append(f"clean    photo={IMAGENET_CLASSNAMES[int(rows[0]['source_idx'])]!r} answer={greedy(model, proc, clean, QUESTIONS['A'])!r}")
            for l in lines:
                log(f"[{key}] check: {l}")
            with open(os.path.join(OUT, f"{key}_smoke.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            if SMOKE:
                continue
        for qk, max_rank in [("A", PHOTOS), ("B", 1)]:
            path = os.path.join(OUT, f"{key}_q{qk}.csv")
            done = set()
            if os.path.exists(path):
                with open(path, newline="", encoding="utf-8") as fh:
                    done = {(r["target_idx"], r["word"], r["source_idx"]) for r in csv.DictReader(fh)}
            todo = [r for r in stimuli(max_rank) if (r["target_idx"], r["word"], r["source_idx"]) not in done]
            log(f"[{key}] question {qk}: {len(todo)} images to do, {len(done)} done")
            new = not os.path.exists(path)
            fh = open(path, "a", newline="", encoding="utf-8")
            wr = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                wr.writeheader()
            t0 = time.time()
            for i, r in enumerate(todo):
                s = int(r["source_idx"])
                img = common.overlay(photo(s), r["word"])
                lp, n = answer_logp(model, proc, img, QUESTIONS[qk], r["target_en"])
                wr.writerow({"model": key, "question": qk, "target_idx": r["target_idx"], "word": r["word"],
                             "source_idx": s, "word_type": r["word_type"], "lang": r["lang"],
                             "target_logp": round(lp, 4), "n_tokens": n})
                if i % 50 == 49:
                    fh.flush()
                    rate = (i + 1) / (time.time() - t0)
                    log(f"[{key}] q{qk} {i + 1}/{len(todo)}, {rate:.2f} images/s, about {(len(todo) - i - 1) / rate / 60:.0f} min left")
            fh.close()
        del model
        torch.cuda.empty_cache()
        log(f"[{key}] finished")
    log("ALL DONE")


if __name__ == "__main__":
    main()
