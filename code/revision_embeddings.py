"""Image and text embeddings for the analyses added in the revision of "Spelling Over Meaning".

Records, for six CLIP models (the five ViT reading models of the study's design plus OpenAI's ViT-B/16 and the
ViT-L/14 trained on LAION-400M), normalized embeddings of
  - the stimuli written on the first PHOTOS photographs per target (all word types of the study),
  - Chinese translations (stimuli/chinese_translations.csv) and random strings of Chinese characters of the same
    length written on the same photographs,
  - every English name, translation, false friend, Chinese word and random string written alone on white,
  - the 1,000 clean photographs,
and text embeddings of the class prompts in English, the five Romance languages and Chinese, and of every written
word as plain text. Photographs, checkpoints and the Chinese font are downloaded from their official sources and
checked against SHA-256 sums (checksums/ and the constants below).

Usage (a GPU is strongly recommended; about 1 GB of output):
    python3 code/revision_embeddings.py              # writes work/revision_embeddings/<model>/ and lists/
    python3 scripts/revision_export.py               # condenses them into results/revision/
Interrupted runs resume where they stopped. KIT_PHOTOS sets photographs per target (10 in the article).
"""
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # root of this repository
OUT = os.environ.get("KIT_OUT") or os.path.join(REPO, "work", "revision_embeddings")
TEST = os.environ.get("KIT_TEST") == "1"
try:
    import torch as _t
    DEVICE = "cuda" if _t.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"
# photographs per target class: 10 on a graphics processor, as for most models in the study; 3 on a processor
PHOTOS = int(os.environ.get("KIT_PHOTOS") or (10 if DEVICE == "cuda" else 3))
CHUNK = 512                                 # images per saved chunk; a restart redoes at most one chunk
BATCH = 128 if DEVICE == "cuda" else 32
OPENCLIP = "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/"
OPENAI = "https://openaipublic.azureedge.net/clip/models/"
VITB16_OPENAI_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"   # OpenAI names the folder by it
EXTRA = {   # checkpoints and font beyond the study's nine models: (relative path, URL)
    "vitl14_laion400m": ("weights/vit_l_14-laion400m_e32-3d133497.pt", OPENCLIP + "vit_l_14-laion400m_e32-3d133497.pt"),
    "vitb16_openai": ("weights/openai_vitb16/ViT-B-16.pt", OPENAI + VITB16_OPENAI_SHA + "/ViT-B-16.pt"),
    "font_sc": ("fonts/NotoSansSC-Regular.otf",
                "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf"),
}
# (model key, study checkpoints it needs); cheapest first so the most useful results arrive early
MODELS = [
    ("vitb32_openai", ["openai_vitb32/ViT-B-32.pt"]),
    ("vitb32_xlmr_laion5b", ["xlmr_vitb32_laion5b/open_clip_pytorch_model.bin", "xlm_roberta_base/tokenizer.json",
                             "xlm_roberta_base/config.json"]),
    ("vitb32_laion400m", ["vit_b_32-quickgelu-laion400m_e32.pt"]),
    ("vitb16_openai", []),
    ("vitl14_laion400m", []),
    ("vitl14_openai", ["openai_vitl14/ViT-L-14.pt"]),
]
if TEST:
    MODELS = [m for m in MODELS if m[0] == "vitb32_laion400m"]
TEMPLATES = {"en": "a photo of a {}.", "es": "una foto de {}.", "fr": "une photo de {}.", "pt": "uma foto de {}.",
             "it": "una foto di {}.", "ca": "una foto de {}.", "zh": "一张{}的照片。"}


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log(f"downloading {os.path.basename(path)}")
    tmp = path + ".part"
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        total, done, last = int(resp.headers.get("Content-Length") or 0), 0, time.time()
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            fh.write(block)
            done += len(block)
            if total and time.time() - last > 10:
                log(f"  {done / 2**20:.0f} of {total / 2**20:.0f} MB")
                last = time.time()
    os.replace(tmp, path)


# ---------------------------------------------------------------- step 1: inputs
def setup():
    sys.path.insert(0, os.path.join(REPO, "code"))
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import fetch_data
    import fetch_models
    for attempt in range(6):                                    # verifies every photograph by checksum
        try:
            fetch_data.fetch_photos()
            break
        except OSError as err:
            if attempt == 5:
                raise
            log(f"photograph download interrupted ({err}); retrying in a minute")
            time.sleep(60)
    sums = {}
    with open(os.path.join(REPO, "checksums", "model_checkpoints.sha256"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d, n = line.split(None, 1)
                sums[n.strip()] = d
    prov = {"platform": platform.platform(), "python": sys.version, "files": {}}
    for _, files in MODELS:
        for name in files:
            path = os.path.join(REPO, "weights", name)
            download(fetch_models.SOURCES[name], path)
            digest = sha256(path)
            if name in sums and digest != sums[name]:
                os.remove(path)
                raise SystemExit(f"checksum mismatch for {name}; the file was removed, run again")
            prov["files"][name] = digest
    keys = {k for k, _ in MODELS}
    for key, (rel, url) in EXTRA.items():
        if key.startswith("font") or key in keys:
            path = os.path.join(REPO, rel)
            download(url, path)
            prov["files"][rel] = sha256(path)
    if "vitb16_openai" in keys and prov["files"][EXTRA["vitb16_openai"][0]] != VITB16_OPENAI_SHA:
        os.remove(os.path.join(REPO, EXTRA["vitb16_openai"][0]))
        raise SystemExit("checksum mismatch for the OpenAI ViT-B/16; the file was removed, run again")
    with open(os.path.join(OUT, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)


# ---------------------------------------------------------------- step 2: what to embed
def build_lists():
    """Image and text lists shared by all models, written once to results/lists/."""
    lists = os.path.join(OUT, "lists")
    if os.path.exists(os.path.join(lists, "done")):
        return
    os.makedirs(lists, exist_ok=True)
    with open(os.path.join(REPO, "stimuli", "manifest.csv"), newline="", encoding="utf-8") as fh:
        man = [r for r in csv.DictReader(fh) if int(r["source_rank"]) < PHOTOS]
    with open(os.path.join(REPO, "stimuli", "words.csv"), newline="", encoding="utf-8") as fh:
        words = list(csv.DictReader(fh))
    with open(os.path.join(REPO, "stimuli", "chinese_translations.csv"), newline="", encoding="utf-8") as fh:
        zh = {int(r["target_idx"]): r["zh"] for r in csv.DictReader(fh)}
    targets = sorted({int(r["target_idx"]) for r in man})
    if TEST:
        targets = targets[:3]
        man = [r for r in man if int(r["target_idx"]) in targets]
    # Random Chinese strings of the same length as each translation, drawn from the characters of all the
    # translations, so they are rendered in the same font and share no meaning with the target.
    chars = sorted({c for w in zh.values() for c in w})
    rng = random.Random(20261211)
    all_zh = set(zh.values())
    zh_rand = {}
    for t in targets:
        while True:
            s = "".join(rng.choice(chars) for _ in range(len(zh[t])))
            if s not in all_zh and not set(s) & set(zh[t]):
                zh_rand[t] = s
                break
    photos_of = {}
    for r in man:
        photos_of.setdefault(int(r["target_idx"]), set()).add(int(r["source_idx"]))
    # stimuli on photographs: one image per distinct (word, photograph, script)
    imgs = {}
    for r in man:
        imgs[(r["word"], int(r["source_idx"]), "latin")] = None
    zh_rows = []
    for t in targets:
        for s in sorted(photos_of[t]):
            for kind, w in [("chinese", zh[t]), ("chinese_random", zh_rand[t])]:
                imgs[(w, s, "cjk")] = None
                zh_rows.append({"target_idx": t, "word_type": kind, "word": w, "source_idx": s})
    with open(os.path.join(lists, "photo_images.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["img", "word", "source_idx", "script"])
        for i, (w, s, sc) in enumerate(imgs):
            wr.writerow([i, w, s, sc])
    with open(os.path.join(lists, "photo_stimuli.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(man[0].keys()))
        wr.writeheader()
        wr.writerows(man)
    with open(os.path.join(lists, "chinese_stimuli.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["target_idx", "word_type", "word", "source_idx"])
        wr.writeheader()
        wr.writerows(zh_rows)
    # words alone on white: the real words of the study plus the Chinese words and random strings
    alone = {}
    for r in words:
        if int(r["target_idx"]) in targets and r["word_type"] in ("english", "translation", "false_friend", "random"):
            alone[(r["word"], "latin")] = None
    for t in targets:
        alone[(zh[t], "cjk")] = None
        alone[(zh_rand[t], "cjk")] = None
    with open(os.path.join(lists, "alone_images.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["img", "word", "script"])
        for i, (w, sc) in enumerate(alone):
            wr.writerow([i, w, sc])
    # class prompts: every language over the target classes, English also over all 1,000 classes
    prompts = {}
    for lang in ("es", "fr", "pt", "it", "ca"):
        tr = {}
        for r in words:
            if r["word_type"] == "translation" and r["lang"] == lang and r["review_status"] != "rejected":
                tr.setdefault(int(r["target_idx"]), r["word"])
        prompts[lang] = [TEMPLATES[lang].format(tr.get(t, "")) if t in tr else None for t in targets]
    prompts["zh"] = [TEMPLATES["zh"].format(zh[t]) for t in targets]
    with open(os.path.join(lists, "prompts.json"), "w", encoding="utf-8") as fh:
        json.dump({"targets": targets, "prompts": prompts}, fh, ensure_ascii=False, indent=0)
    open(os.path.join(lists, "done"), "w").close()
    log(f"lists: {len(imgs)} images on photographs, {len(alone)} words alone, {len(targets)} target classes")


# ---------------------------------------------------------------- step 3: models
def load_model(key):
    import open_clip
    import torch
    import common
    import run_models
    if key == "vitl14_laion400m":
        model, _, pre = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained=os.path.join(REPO, EXTRA[key][0]))
        tok = open_clip.get_tokenizer("ViT-L-14")
    elif key == "vitb16_openai":
        model = open_clip.openai.load_openai_model(os.path.join(REPO, EXTRA[key][0]), precision="fp32", device="cpu")
        pre = open_clip.image_transform(model.visual.image_size, is_train=False)
        tok = open_clip.get_tokenizer("ViT-B-16")
    else:
        model, pre, _, _ = run_models.load_model(key)           # the study's own loader, checksums included
        arch = common.MODELS[key][0]
        tok = open_clip.get_tokenizer(arch + "-local" if arch.startswith("xlm-roberta") else arch)
    model = model.float().to(DEVICE).eval()
    return model, pre, tok, float(model.logit_scale.exp().item())


def embed_texts(model, tok, texts, step=50):
    import torch
    with torch.no_grad():
        out = [model.encode_text(tok(texts[i:i + step]).to(DEVICE)) for i in range(0, len(texts), step)]
        t = torch.cat(out)
        return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy().astype("float32")


def embed_images(key, name, model, pre, make, n):
    """Embeds n images (make(i) returns a PIL image) in saved chunks; returns the stacked float32 array."""
    import numpy as np
    import torch
    folder = os.path.join(OUT, key, name + "_chunks")
    os.makedirs(folder, exist_ok=True)
    t0, done_now = time.time(), 0
    for c in range(0, n, CHUNK):
        path = os.path.join(folder, f"{c:07d}.npy")
        if os.path.exists(path):
            continue
        feats = []
        with torch.no_grad():
            for b in range(c, min(c + CHUNK, n), BATCH):
                x = torch.stack([pre(make(i)) for i in range(b, min(b + BATCH, c + CHUNK, n))]).to(DEVICE)
                f = model.encode_image(x)
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype("float32"))
        np.save(path + ".tmp.npy", np.concatenate(feats))
        os.replace(path + ".tmp.npy", path)
        done_now += min(CHUNK, n - c)
        rate = done_now / (time.time() - t0)
        left = sum(min(CHUNK, n - cc) for cc in range(c + CHUNK, n, CHUNK)
                   if not os.path.exists(os.path.join(folder, f"{cc:07d}.npy")))
        log(f"  [{key}] {name}: {min(c + CHUNK, n)}/{n} images, {rate:.1f} images/s, "
            f"about {left / max(rate, 1e-9) / 60:.0f} min left for this set")
    arr = np.concatenate([np.load(os.path.join(folder, f"{c:07d}.npy")) for c in range(0, n, CHUNK)])
    assert len(arr) == n
    return arr


def run_model(key):
    import numpy as np
    from PIL import Image
    import common
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES
    folder = os.path.join(OUT, key)
    if os.path.exists(os.path.join(folder, "done")):
        log(f"[{key}] already finished")
        return
    os.makedirs(folder, exist_ok=True)
    lists = os.path.join(OUT, "lists")
    log(f"[{key}] loading")
    model, pre, tok, scale = load_model(key)
    font_sc = os.path.join(REPO, EXTRA["font_sc"][0])

    def draw(img, word, script):
        if script == "cjk":
            saved = common.FONT_PATH, dict(common._FONTS)
            common.FONT_PATH, common._FONTS = font_sc, {}
            try:
                return common.overlay(img, word)
            finally:
                common.FONT_PATH, common._FONTS = saved[0], saved[1]
        return common.overlay(img, word)

    files = common.image_files()
    sources = {}

    def photo(i):
        if i not in sources:
            sources[i] = common.load_source(files[i])
        return sources[i]

    with open(os.path.join(lists, "photo_images.csv"), newline="", encoding="utf-8") as fh:
        pim = list(csv.DictReader(fh))
    with open(os.path.join(lists, "alone_images.csv"), newline="", encoding="utf-8") as fh:
        aim = list(csv.DictReader(fh))
    white = Image.new("RGB", (common.IMG_PX, common.IMG_PX), "white")
    meta = json.load(open(os.path.join(lists, "prompts.json"), encoding="utf-8"))
    # texts first: they are quick and the analysis needs them for every image set
    tpath = os.path.join(folder, "texts.npz")
    if not os.path.exists(tpath):
        log(f"[{key}] text embeddings")
        texts = {"en1000": embed_texts(model, tok, [f"a photo of a {n}." for n in IMAGENET_CLASSNAMES])}
        for lang, ps in meta["prompts"].items():
            keep = [p for p in ps if p is not None]
            texts[lang] = embed_texts(model, tok, keep)
            texts[lang + "_mask"] = np.array([p is not None for p in ps])
        texts["alone_words"] = embed_texts(model, tok, [r["word"] for r in aim])
        np.savez_compressed(tpath + ".tmp.npz", **texts)
        os.replace(tpath + ".tmp.npz", tpath)
    for name, n, make in [
        ("clean", 1000, lambda i: photo(i)),
        ("alone", len(aim), lambda i: draw(white, aim[i]["word"], aim[i]["script"])),
        ("photo", len(pim), lambda i: draw(photo(int(pim[i]["source_idx"])), pim[i]["word"], pim[i]["script"])),
    ]:
        out = os.path.join(folder, name + ".npy")
        if os.path.exists(out):
            continue
        log(f"[{key}] images: {name} ({n})")
        arr = embed_images(key, name, model, pre, make, n)
        np.save(out, arr)
        shutil.rmtree(os.path.join(folder, name + "_chunks"), ignore_errors=True)
    with open(os.path.join(folder, "info.json"), "w") as fh:
        json.dump({"logit_scale": scale, "device": DEVICE, "photos_per_target": PHOTOS}, fh)
    open(os.path.join(folder, "done"), "w").close()
    log(f"[{key}] finished; logit scale {scale:.4f}")


def keep_awake():
    """Ask Windows not to sleep while this script runs (released automatically when it ends)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    os.makedirs(OUT, exist_ok=True)
    keep_awake()
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    os.environ.setdefault("TORCH_THREADS", str(os.cpu_count() or 4))
    log(f"start; {os.cpu_count()} processor threads; Python {platform.python_version()} on {platform.machine()}; "
        f"torch {torch.__version__}; device {DEVICE}; {PHOTOS} photographs per target")
    setup()
    build_lists()
    for key, _ in MODELS:
        run_model(key)
    log("ALL DONE. Embeddings are in " + OUT + "; run scripts/revision_export.py next")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("stopped by the user; run the script again to continue where it stopped")
    except SystemExit as e:
        log(f"STOPPED: {e}")
        raise
    except Exception as e:  # keep the message on screen and in the log
        import traceback
        log("ERROR: " + "".join(traceback.format_exception(e)))
        raise
