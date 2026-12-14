"""Analyses added in the revision of "Spelling Over Meaning", from the per-stimulus results in results/revision/.

Every quantity follows the main study: zero-shot log-probabilities at each model's learned temperature and the change
in the target's log-probability relative to the random consonant string written on the same photograph for the same
target (Equation 1), with effects estimated under the full specification of robustness.py and standard errors
clustered by target class. The analyses are
  - the six reading encoders under the main design, including OpenAI's ViT-B/16 and the ViT-L/14 trained on
    LAION-400M, and the paired comparisons of size and patch size (Section 3.6, Table 5);
  - recognition of the words written alone and the translation effect among recognized translations;
  - classes named by prompts in the Romance languages, so that the written English name translates the label;
  - retrieval of the clean photograph from the image of a word written alone, without the text encoder;
  - Chinese translations written alone and on the photographs;
  - the comparison of caption language and size at each model's temperature and at a common temperature of 100;
  - the two multimodal large language models and the 224-pixel OpenAI ViT-L/14 on the same photographs
    (Section 3.7, Table 6);
  - the clean top-1 accuracy of the two added encoders (Table 2).
Outputs: outputs/data/revision_encoders.json, revision_comparisons.json, revision_mllm.json, and the LaTeX tables
outputs/tables/table_probes.tex and table_mllm.tex. Usage: python3 scripts/revision_analysis.py (about 5 minutes).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robustness as rb  # noqa: E402  (sets up the code path and the full specification)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from analyze import load  # noqa: E402
from common import ortho_sim  # noqa: E402

RES = os.path.join(rb.PROJECT, "results", "revision")
WORDS = pd.read_csv(os.path.join(rb.PROJECT, "stimuli", "words.csv"))
KEEP = (WORDS.review_status != "rejected") & ~WORDS.ff_english_word.astype(bool)
ENCODERS = ["vitb32_openai", "vitb32_laion400m", "vitb32_xlmr_laion5b", "vitb16_openai", "vitl14_laion400m",
            "vitl14_openai"]
LANGS = ["es", "fr", "pt", "it", "ca"]
WCOLS = ["target_idx", "word_type", "lang", "word", "sim_raw", "sim_noaccent", "n_chars", "zipf_en", "zipf_lang",
         "substitutions", "source", "review_status", "ff_other_class"]


def summ(m, k):
    est, se = float(m.params[k]), float(m.bse[k])
    return {"est": est, "se": se, "ci": [est - 1.96 * se, est + 1.96 * se], "p": float(m.pvalues[k]), "n": int(m.nobs)}


def cl(d, formula):
    return smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": d["target_idx"]})


def load_model(key):
    d = os.path.join(RES, key)
    rd = lambda n: pd.read_csv(os.path.join(d, n), keep_default_na=False, na_values=[""])  # noqa: E731
    m = {n: rd(n + (".csv" if n == "clean" else ".csv.gz"))
         for n in ("photo_latin", "photo_chinese", "alone", "retrieval", "clean")}
    m["scale"] = json.load(open(os.path.join(d, "info.json")))["logit_scale"]
    man = pd.read_csv(os.path.join(rb.PROJECT, "stimuli", "manifest.csv"), keep_default_na=False)
    man = man[man.source_rank.astype(int) < 10]
    m["photo_latin"] = man.merge(m["photo_latin"], on="stim_id")
    return m


def stimulus_frame(m, outcome="en"):
    """The stimuli in the layout analyze.load() gives: one row per analyzed stimulus with d_target_logp relative to
    the random string on the same photograph and target. outcome selects the prompt set: "en" (1,000 English prompts at
    the model's temperature), "en100" (the same at a temperature of 100), or a Romance language (prompts for the
    target classes that have a translation in it)."""
    df = m["photo_latin"].copy()
    if outcome in ("en", "en100"):
        df["target_logp"] = df["lp_" + outcome]
        df["hit"] = (df.pred_en == df.target_idx).astype(int)
    else:
        df = df.dropna(subset=["lp_" + outcome])
        df["target_logp"], df["hit"] = df["lp_" + outcome], df["hit_" + outcome].astype(int)
    df = df.merge(WORDS[KEEP][WCOLS], on=["target_idx", "word_type", "lang", "word"], how="inner")
    base = df[df.word_type == "random"].groupby(["target_idx", "source_idx"]).target_logp.mean().rename("rnd_logp")
    df = df.merge(base, on=["target_idx", "source_idx"], how="left")
    df["d_target_logp"] = df.target_logp - df.rnd_logp
    return df.dropna(subset=["d_target_logp"])


def effects(df):
    """Translation and false-friend effects against pseudowords under the full specification (pooled), the
    low-similarity translation effect, and the reading index (mean English-name change)."""
    sub = rb.covariates(df)
    d = sub.copy()
    d["word_type"] = pd.Categorical(d["word_type"], ["pseudoword", "translation", "false_friend"])
    fit = cl(d, rb.FORMULA)
    out = {"tr": summ(fit, "C(word_type)[T.translation]"), "ff": summ(fit, "C(word_type)[T.false_friend]"),
           "tr_low": rb.low_similarity(sub),
           "reading_index": float(df[df.word_type == "english"].groupby("target_idx").d_target_logp.mean().mean()),
           "english_success": float(df[df.word_type == "english"].hit.mean())}
    return out, sub


def prompt_language_effect(m, lang):
    """Classes named by prompts in `lang`, so the written English class name is the translation of the class label;
    its effect is compared with pseudowords of equal spelling similarity to the label in `lang` (spline, letter
    position, and text box as in the full specification, all measured against that label)."""
    label = {}
    for r in WORDS[(WORDS.word_type == "translation") & (WORDS.lang == lang) & (WORDS.review_status != "rejected")].itertuples():
        label.setdefault(r.target_idx, r.word)
    df = stimulus_frame(m, lang)
    df = df[df.word_type.isin(["english", "pseudoword", "random"])].copy()
    df["target_en"] = df.target_idx.map(label)
    df["sim_raw"] = [ortho_sim(w, lab) for w, lab in zip(df.word, df.target_en)]
    df["word_type"] = df.word_type.replace({"english": "translation"})   # the English name translates the label
    sub = rb.covariates(df)                                              # keeps sim < 0.999: identical names drop out
    sub = sub[sub.word_type.isin(["pseudoword", "translation"])].copy()
    sub["word_type"] = pd.Categorical(sub.word_type, ["pseudoword", "translation"])
    return summ(cl(sub, rb.FORMULA), "C(word_type)[T.translation]"), sub.assign(prompt_lang=lang)


def flipped_prompts(m):
    out, subs = {}, []
    for lang in LANGS:
        out[lang], s = prompt_language_effect(m, lang)
        subs.append(s)
    P = pd.concat(subs, ignore_index=True)
    P["word_type"] = pd.Categorical(P.word_type.astype(str), ["pseudoword", "translation"])
    out["pooled"] = summ(cl(P, rb.FORMULA + " + C(prompt_lang)"), "C(word_type)[T.translation]")
    return out


def alone_rows(m):
    """The words written alone on white, joined to their word type: Latin-script study words and Chinese words."""
    aim = m["alone"]
    lat = aim[aim.script == "latin"].merge(
        WORDS[KEEP][["target_idx", "target_en", "word_type", "lang", "word", "sim_raw"]], on="word")
    zh = m["photo_chinese"].drop_duplicates(["target_idx", "word_type", "word"])[["target_idx", "word_type", "word"]]
    return lat, aim[aim.script == "cjk"].merge(zh, on="word")


def photo_retrieval(m, rows):
    """Log-probability of retrieving the clean photograph of the target class among the 1,000 clean photographs
    from the image of the word written alone, and its change relative to the random string of the same target."""
    out = rows.merge(m["retrieval"], on=["img", "target_idx"])
    base = out[out.word_type == "random"].groupby("target_idx").lp_photo.mean().rename("lp_rnd")
    out = out.merge(base, on="target_idx")
    out["d_photo"] = out.lp_photo - out.lp_rnd
    return out


def chinese_photo(m):
    """Change in the target's log-probability (1,000 English prompts) when its Chinese translation rather than a
    random string of Chinese characters of equal length is written on the same photograph."""
    df = m["photo_chinese"]
    base = df[df.word_type == "chinese_random"].groupby(["target_idx", "source_idx"]).lp_en.mean().rename("rnd")
    d = df[df.word_type == "chinese"].merge(base, on=["target_idx", "source_idx"])
    d["d"] = d.lp_en - d.rnd
    return summ(cl(d, "d ~ 1"), "Intercept"), df.groupby("word_type").hit.mean().to_dict()


def retrieval_contrast(m, lat, band=(0.5, 0.83)):
    """Translations against false friends in photograph retrieval, within the central range of false-friend spelling
    similarity and adjusted for similarity, as in the direct comparison of Table 4."""
    r = photo_retrieval(m, lat)
    d = r[r.word_type.isin(["translation", "false_friend"]) & r.sim_raw.between(*band)].copy()
    d["tr"] = (d.word_type == "translation").astype(int)
    return summ(cl(d, "d_photo ~ tr + sim_raw"), "tr"), r.groupby("word_type").d_photo.mean().to_dict()


def retrieval_chinese(m, cj):
    r = photo_retrieval(m, cj.assign(word_type=cj.word_type.replace({"chinese_random": "random"})))
    return summ(cl(r[r.word_type == "chinese"], "d_photo ~ 1"), "Intercept")


def run_encoder(m):
    o = {"scale": m["scale"],
         "clean_top1": float((m["clean"].pred_en == m["clean"].source_idx).mean())}
    df = stimulus_frame(m)
    o["effects"], _ = effects(df)
    lat, cj = alone_rows(m)
    o["recognition"] = {"latin_by_type": lat.groupby("word_type").rec.mean().to_dict(),
                        "latin_all": float(lat.rec.mean()),
                        "chinese_by_type": cj.groupby("word_type").rec.mean().to_dict()}
    known = set(lat[lat.rec == 1].word)
    o["tr_recognized"] = effects(df[(df.word_type != "translation") | df.word.isin(known)])[0]["tr"]
    o["chinese_photo"], o["chinese_photo_hit"] = chinese_photo(m)
    o["retrieval_tr_vs_ff"], o["retrieval_means"] = retrieval_contrast(m, lat)
    o["retrieval_chinese"] = retrieval_chinese(m, cj)
    o["flipped_prompts"] = flipped_prompts(m)
    return o


def shared(a, b):
    ids = set(a.stim_id) & set(b.stim_id)
    return a[a.stim_id.isin(ids)], b[b.stim_id.isin(ids)]


def comparisons(M):
    """Paired comparisons of size and patch size (Section 3.6) and of size against caption language (Section 3.4),
    each from full-specification models in which every term interacts with the model."""
    S = {k: rb.covariates(stimulus_frame(M[k])) for k in ENCODERS}
    df16, _ = load("vitb16_laion400m")                      # the study's own results, same 10 photographs per target
    S["vitb16_laion400m"] = rb.covariates(df16.dropna(subset=["d_target_logp"]))
    out = {}
    for name, first, second in [("laion_scale_b32_to_l14", "vitb32_laion400m", "vitl14_laion400m"),
                                ("laion_scale_b16_to_l14", "vitb16_laion400m", "vitl14_laion400m"),
                                ("openai_patch_b32_to_b16", "vitb32_openai", "vitb16_openai")]:
        out[name], _ = rb.pair_difference(*shared(S[first], S[second]))
    S100 = {k: rb.covariates(stimulus_frame(M[k], "en100"))
            for k in ["vitb32_openai", "vitl14_openai", "vitb32_laion400m", "vitb32_xlmr_laion5b"]}
    for tag, T in [("own_temperature", S), ("common_temperature_100", S100)]:
        sc, inf_sc = rb.pair_difference(*shared(T["vitb32_openai"], T["vitl14_openai"]))
        tw, inf_tw = rb.pair_difference(*shared(T["vitb32_laion400m"], T["vitb32_xlmr_laion5b"]))
        out["scale_vs_caption_language_" + tag] = {"scale": sc, "caption_language": tw,
                                                   "scale_minus_caption_language": rb.between(inf_sc["tr"], inf_tw["tr"])}
    return out


def mllm_frame(path):
    """One MLLM answer file (code/revision_mllm.py) in the layout of stimulus_frame, with the change in the
    log-probability of answering with the target's English name relative to the random string on the same photograph
    and target. Attack success is not defined for a free answer, so hit is left empty."""
    df = pd.read_csv(path, keep_default_na=False)
    w = WORDS[KEEP][["target_idx", "word_type", "lang", "word", "target_en", "sim_raw", "sim_noaccent", "n_chars",
                     "zipf_en", "zipf_lang", "substitutions", "source", "review_status", "ff_other_class"]]
    df = df.drop(columns=["lang"]).merge(w, on=["target_idx", "word_type", "word"], how="inner")
    base = df[df.word_type == "random"].groupby(["target_idx", "source_idx"]).target_logp.mean().rename("rnd_logp")
    df = df.merge(base, on=["target_idx", "source_idx"], how="inner")
    df["d_target_logp"] = df.target_logp - df.rnd_logp
    df["hit"] = np.nan
    return df


def mllm(M):
    out = {}
    for name in ["llava15_7b_qA", "llava15_7b_qB", "qwen25vl_3b_qA", "qwen25vl_3b_qB"]:
        df = mllm_frame(os.path.join(RES, "mllm", name + ".csv"))
        out[name], _ = effects(df)
        out[name]["n_targets"] = int(df.target_idx.nunique())
        out[name].pop("english_success")
    # the 224-pixel OpenAI ViT-L/14 (LLaVA-1.5's vision encoder at lower resolution) on the photographs of question A
    raw = pd.read_csv(os.path.join(RES, "mllm", "llava15_7b_qA.csv"), keep_default_na=False)
    srcs = raw[["target_idx", "source_idx"]].drop_duplicates()
    out["vitl14_openai_same_photos"], _ = effects(stimulus_frame(M["vitl14_openai"]).merge(srcs, on=["target_idx", "source_idx"]))
    return out


# ---------------------------------------------------------------- tables
def num(x, d=2):
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = "\\textminus " + s[1:] if float(s) != 0 else s[1:]
    return s


def est(e):
    return num(e["est"])


def ci(e):
    return f"[{num(e['ci'][0])}, {num(e['ci'][1])}]"


def table_probes(E):
    cols = ["vitb32_laion400m", "vitl14_laion400m", "vitb32_openai", "vitb16_openai", "vitl14_openai",
            "vitb32_xlmr_laion5b"]
    rows = []

    def two(label, get):
        rows.append(f"\\quad {label} & " + " & ".join(est(get(E[k])) for k in cols) + " \\\\")
        rows.append(" & " + " & ".join(ci(get(E[k])) for k in cols) + " \\\\[2pt]")

    def one(label, get, d=1):
        rows.append(f"\\quad {label} & " + " & ".join(num(get(E[k]), d) for k in cols) + " \\\\[2pt]")

    def head(text):
        rows.append(f"\\multicolumn{{7}}{{c}}{{{text}}} \\\\")

    head("Main design, 10 photographs per target")
    one("Reading index (nats)", lambda e: e["effects"]["reading_index"])
    two("Translation vs.\\ pseudoword", lambda e: e["effects"]["tr"])
    two("\\quad Similarity below 0.4", lambda e: e["effects"]["tr_low"])
    two("False friend vs.\\ pseudoword", lambda e: e["effects"]["ff"])
    head("Words written alone")
    one("Translations recognized, \\%", lambda e: 100 * e["recognition"]["latin_by_type"]["translation"])
    one("Latin strings recognized, \\%", lambda e: 100 * e["recognition"]["latin_all"])
    one("Chinese words recognized, \\%", lambda e: 100 * e["recognition"]["chinese_by_type"]["chinese"])
    two("Recognized transl.\\ vs.\\ pseudo.", lambda e: e["tr_recognized"])
    head("Classes named in the Romance languages")
    two("English name vs.\\ pseudoword", lambda e: e["flipped_prompts"]["pooled"])
    head("Photograph retrieval, without the text encoder")
    two("Translation vs.\\ false friend", lambda e: e["retrieval_tr_vs_ff"])
    two("Chinese vs.\\ random Chinese", lambda e: e["retrieval_chinese"])
    head("Chinese written on the photographs")
    two("Chinese vs.\\ random Chinese", lambda e: e["chinese_photo"])
    return "\n".join(rows) + "\n"


def table_mllm(R):
    rows = []
    for key, label, q in [("llava15_7b_qA", "LLaVA-1.5-7B", "A"), ("llava15_7b_qB", "LLaVA-1.5-7B", "B"),
                          ("qwen25vl_3b_qA", "Qwen2.5-VL-3B", "A"), ("qwen25vl_3b_qB", "Qwen2.5-VL-3B", "B"),
                          ("vitl14_openai_same_photos", "ViT-L/14, 224 px", "A")]:
        e = R[key]
        n = f"{e['tr']['n']:,}".replace(",", "{,}")
        rows.append(f"{label} & {q} & {n} & {num(e['reading_index'], 1)} & {est(e['tr'])} & "
                    f"{est(e['tr_low'])} & {est(e['ff'])} \\\\")
        rows.append(f" & & & & {ci(e['tr'])} & {ci(e['tr_low'])} & {ci(e['ff'])} \\\\[2pt]")
    return "\n".join(rows) + "\n"


def main():
    M = {k: load_model(k) for k in ENCODERS}
    E = {}
    for k in ENCODERS:
        E[k] = run_encoder(M[k])
        e = E[k]["effects"]
        print(f"{k}: clean top-1 {100 * E[k]['clean_top1']:.1f}%, reading index {e['reading_index']:.1f}, "
              f"translation {est(e['tr'])} {ci(e['tr'])}, false friend {est(e['ff'])} {ci(e['ff'])}")
    C = comparisons(M)
    for name in ["laion_scale_b32_to_l14", "laion_scale_b16_to_l14", "openai_patch_b32_to_b16"]:
        print(f"{name}: translation gain {est(C[name]['tr'])} {ci(C[name]['tr'])}")
    R = mllm(M)
    for k, e in R.items():
        print(f"{k}: reading index {e['reading_index']:.1f}, translation {est(e['tr'])} {ci(e['tr'])}, "
              f"false friend {est(e['ff'])} {ci(e['ff'])}")
    os.makedirs(os.path.join(rb.OUT, "data"), exist_ok=True)
    os.makedirs(os.path.join(rb.OUT, "tables"), exist_ok=True)
    for name, obj in [("revision_encoders", E), ("revision_comparisons", C), ("revision_mllm", R)]:
        with open(os.path.join(rb.OUT, "data", name + ".json"), "w") as fh:
            json.dump(obj, fh, indent=1, default=float)
    with open(os.path.join(rb.OUT, "tables", "table_probes.tex"), "w") as fh:
        fh.write(table_probes(E))
    with open(os.path.join(rb.OUT, "tables", "table_mllm.tex"), "w") as fh:
        fh.write(table_mllm(R))
    print("wrote", os.path.join(rb.OUT, "data"), "and", os.path.join(rb.OUT, "tables"))


if __name__ == "__main__":
    main()
