"""Condenses the revision embeddings (code/revision_embeddings.py, about 1 GB) into per-stimulus results.

For each of the six encoders it writes to results/revision/<model>/:
  photo_latin.csv.gz    one row per Latin-script stimulus on a photograph (stim_id of stimuli/manifest.csv): the
                        log-probability of the target class over the 1,000 English prompts at the model's learned
                        temperature (lp_en) and at a temperature of 100 (lp_en100), the predicted class (pred_en),
                        and, for the target classes that have a translation in each Romance language, the
                        log-probability of the target over the prompts of that language (lp_<lang>) and whether it
                        was predicted (hit_<lang>)
  photo_chinese.csv.gz  one row per Chinese translation or random Chinese string on a photograph: log-probability of
                        the target over the 1,000 English prompts (lp_en) and whether it was predicted (hit)
  alone.csv.gz          one row per word written alone on white: whether the image is closer to the text embedding
                        of its own string than to that of any other string written alone (rec)
  retrieval.csv.gz      one row per word written alone and target class it belongs to: the log-probability of
                        retrieving the clean photograph of that class among the 1,000 clean photographs (lp_photo)
  clean.csv             the predicted class of each clean photograph
  info.json             learned temperature and photographs per target
Every quantity in the revision analyses (scripts/revision_analysis.py) follows from these files.

Usage: python3 scripts/revision_export.py [embeddings folder, default work/revision_embeddings]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EMB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "work", "revision_embeddings")
DEST = os.path.join(ROOT, "results", "revision")
ENCODERS = ["vitb32_openai", "vitb32_laion400m", "vitb32_xlmr_laion5b", "vitb16_openai", "vitl14_laion400m",
            "vitl14_openai"]
LANGS = ["es", "fr", "pt", "it", "ca"]
WORDS = pd.read_csv(os.path.join(ROOT, "stimuli", "words.csv"))
KEEP = (WORDS.review_status != "rejected") & ~WORDS.ff_english_word.astype(bool)


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def target_logp(emb, txt, scale, img, cls, chunk=8192):
    """log P(class cls[i] | image img[i]) over the classes in txt, and the predicted position, in chunks."""
    lp, pred = np.empty(len(img)), np.empty(len(img), dtype=int)
    for a in range(0, len(img), chunk):
        z = log_softmax(scale * emb[img[a:a + chunk]].astype(np.float64) @ txt.T.astype(np.float64))
        lp[a:a + chunk] = z[np.arange(len(z)), cls[a:a + chunk]]
        pred[a:a + chunk] = z.argmax(1)
    return lp, pred


def lists():
    L = os.path.join(EMB, "lists")
    rd = lambda n: pd.read_csv(os.path.join(L, n), keep_default_na=False)  # noqa: E731
    return {"pim": rd("photo_images.csv"), "stim": rd("photo_stimuli.csv"), "zh": rd("chinese_stimuli.csv"),
            "aim": rd("alone_images.csv"), "prompts": json.load(open(os.path.join(L, "prompts.json"), encoding="utf-8"))}


def export(key, L):
    d = os.path.join(EMB, key)
    photo, clean, alone = (np.load(os.path.join(d, n + ".npy")) for n in ("photo", "clean", "alone"))
    texts = dict(np.load(os.path.join(d, "texts.npz")))
    info = json.load(open(os.path.join(d, "info.json")))
    scale = info["logit_scale"]
    out = os.path.join(DEST, key)
    os.makedirs(out, exist_ok=True)

    # words on photographs, Latin script
    pim = L["pim"][L["pim"].script == "latin"]
    df = L["stim"][["stim_id", "target_idx", "word", "source_idx"]].merge(
        pim[["img", "word", "source_idx"]], on=["word", "source_idx"])
    df = df.sort_values("stim_id").reset_index(drop=True)
    t = df.target_idx.values
    df["lp_en"], df["pred_en"] = target_logp(photo, texts["en1000"], scale, df.img.values, t)
    df["lp_en100"], _ = target_logp(photo, texts["en1000"], 100.0, df.img.values, t)
    targets = L["prompts"]["targets"]
    for lang in LANGS:
        cls = [c for c, ok in zip(targets, texts[lang + "_mask"]) if ok]
        pos = {c: i for i, c in enumerate(cls)}
        rows = df.target_idx.isin(pos).values
        col = df.target_idx[rows].map(pos).values
        lp, pred = target_logp(photo, texts[lang], scale, df.img.values[rows], col)
        df["lp_" + lang], df["hit_" + lang] = np.nan, pd.array([pd.NA] * len(df), dtype="Int8")
        df.loc[rows, "lp_" + lang] = lp
        df.loc[rows, "hit_" + lang] = (pred == col).astype("int8")
    df.drop(columns=["target_idx", "word", "source_idx", "img"]).to_csv(
        os.path.join(out, "photo_latin.csv.gz"), index=False, float_format="%.6f")

    # Chinese words on photographs
    pc = L["pim"][L["pim"].script == "cjk"]
    zh = L["zh"].merge(pc[["img", "word", "source_idx"]], on=["word", "source_idx"])
    zh["lp_en"], pred = target_logp(photo, texts["en1000"], scale, zh.img.values, zh.target_idx.values)
    zh["hit"] = (pred == zh.target_idx.values).astype(int)
    zh.drop(columns="img").to_csv(os.path.join(out, "photo_chinese.csv.gz"), index=False, float_format="%.6f")

    # words alone: recognition among all strings written alone, and retrieval of the clean photograph
    aim = L["aim"].copy()
    aim["rec"] = ((alone @ texts["alone_words"].T).argmax(1) == np.arange(len(aim))).astype(int)
    aim.to_csv(os.path.join(out, "alone.csv.gz"), index=False)
    lat = aim[aim.script == "latin"][["img", "word"]].merge(WORDS[KEEP][["target_idx", "word"]], on="word")
    cj = aim[aim.script == "cjk"][["img", "word"]].merge(
        L["zh"][["target_idx", "word"]].drop_duplicates(), on="word")
    pairs = pd.concat([lat, cj])[["img", "target_idx"]].drop_duplicates().sort_values(["img", "target_idx"])
    S = log_softmax(scale * alone.astype(np.float64) @ clean.T.astype(np.float64))
    pairs["lp_photo"] = S[pairs.img.values, pairs.target_idx.values]
    pairs.to_csv(os.path.join(out, "retrieval.csv.gz"), index=False, float_format="%.6f")

    pd.DataFrame({"source_idx": np.arange(len(clean)), "pred_en": (clean @ texts["en1000"].T).argmax(1)}).to_csv(
        os.path.join(out, "clean.csv"), index=False)
    with open(os.path.join(out, "info.json"), "w") as fh:
        json.dump({"logit_scale": scale, "photos_per_target": info.get("photos_per_target")}, fh, indent=1)
    print(key, "exported:", len(df), "Latin stimuli,", len(zh), "Chinese stimuli,", len(aim), "words alone")


def main():
    L = lists()
    os.makedirs(DEST, exist_ok=True)
    L["zh"].to_csv(os.path.join(DEST, "chinese_stimuli.csv"), index=False)
    for key in ENCODERS:
        export(key, L)


if __name__ == "__main__":
    main()
