"""Checks added in the first revision, from the shipped result files.

1. The full specification with standard errors clustered by target class and photograph (two-way), and with
   fixed effects for each photograph and target, so word types are compared only within the same image.
2. The low-similarity translation effect without the "web" compounds for the class website and without
   translations that share a run of three (or four) letters with the English class name.
3. The direct comparison of translations and false friends within Spanish and within French.
4. What the English-name success rate counts: trials in which the written class already led on the clean photo.
Output: data/revision_checks.json. Usage: python3 scripts/revision_checks.py.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robustness as rb  # noqa: E402  (sets up the code path and the full specification)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from patsy import dmatrices  # noqa: E402

from analyze import load  # noqa: E402
from common import strip_accents  # noqa: E402
from synthesis import tr_vs_ff_matched  # noqa: E402


def summ(m, k):
    est, se = float(m.params[k]), float(m.bse[k])
    return {"est": est, "se": se, "ci": [est - 1.96 * se, est + 1.96 * se], "p": float(m.pvalues[k]), "n": int(m.nobs)}


def fit_pooled(d, how):
    d = d.copy()
    d["word_type"] = pd.Categorical(d["word_type"], ["pseudoword", "translation", "false_friend"])
    ks = {"tr": "C(word_type)[T.translation]", "ff": "C(word_type)[T.false_friend]"}
    if how in ("target", "twoway"):
        g = d["target_idx"] if how == "target" else np.column_stack([d["target_idx"].values, d["source_idx"].values])
        m = smf.ols(rb.FORMULA, d).fit(cov_type="cluster", cov_kwds={"groups": g})
    else:
        y, X = dmatrices(rb.FORMULA, d, return_type="dataframe")
        cell = (d["target_idx"].astype(np.int64) * 10000 + d["source_idx"].astype(np.int64)).values
        X = X.drop(columns="Intercept")
        yd = y.iloc[:, 0] - y.iloc[:, 0].groupby(cell).transform("mean")
        Xd = X - X.groupby(cell).transform("mean")
        Xd = Xd[Xd.columns[Xd.abs().sum() > 1e-9]]
        m = sm.OLS(yd.values, Xd).fit(cov_type="cluster", cov_kwds={"groups": d["target_idx"].values})
    return {lab: summ(m, k) for lab, k in ks.items()}


def low_effect(d):
    d = d[d.word_type.isin(["pseudoword", "translation"])].copy()
    d["word_type"] = pd.Categorical(d["word_type"], ["pseudoword", "translation"])
    return summ(smf.ols(rb.FORMULA, d).fit(cov_type="cluster", cov_kwds={"groups": d["target_idx"]}),
                "C(word_type)[T.translation]")


def shares_segment(word, en, n):
    w, e = strip_accents(word.lower()), strip_accents(en.lower())
    return any(e[i:i + n] in w for i in range(len(e) - n + 1) if " " not in e[i:i + n])


def main():
    res = {}
    for key in rb.READERS:
        df, clean = load(key)
        df = df.dropna(subset=["d_target_logp"])
        sub = rb.covariates(df)
        r = {"pooled": {h: fit_pooled(sub, h) for h in ("target", "twoway", "fe")}}
        low = sub[sub.word_type.isin(["pseudoword", "translation"]) & (sub.sim_raw < 0.4)]
        is_tr = low.word_type == "translation"
        web = is_tr & low.word.str.lower().str.contains("web")
        seg3 = is_tr & np.array([shares_segment(w, e, 3) for w, e in zip(low.word, low.target_en)])
        seg4 = is_tr & np.array([shares_segment(w, e, 4) for w, e in zip(low.word, low.target_en)])
        r["low"] = {"all": low_effect(low), "no_web": low_effect(low[~web]), "no_shared3": low_effect(low[~seg3]),
                    "no_shared4": low_effect(low[~seg4]), "no_web_no_shared3": low_effect(low[~(web | seg3)]),
                    "n_web_words": int(low[web][["target_idx", "word"]].drop_duplicates().shape[0]),
                    "n_shared3_words": int(low[seg3][["target_idx", "word"]].drop_duplicates().shape[0])}
        real = df[df.word_type.isin(["translation", "false_friend"]) & (df.sim_raw < 0.999)]
        ffw = real[real.word_type == "false_friend"].drop_duplicates(["target_idx", "word"])
        trw = real[real.word_type == "translation"].drop_duplicates(["target_idx", "word"])
        lo, hi = ffw.sim_raw.quantile([0.02, 0.98])
        r["shared_range"] = {"ff_band": [float(lo), float(hi)], "tr_words": int(len(trw)),
                             "tr_words_in_band": int(((trw.sim_raw >= lo) & (trw.sim_raw <= hi)).sum())}
        for lang in ("es", "fr"):
            keep = ~df.word_type.isin(["translation", "false_friend"]) | (df.lang == lang)
            est, se, p, n = tr_vs_ff_matched(df[keep])
            r["shared_range"][f"direct_{lang}"] = {"est": float(est), "se": float(se),
                                                    "ci": [float(est - 1.96 * se), float(est + 1.96 * se)],
                                                    "p": float(p), "n": int(n)}
        en = df[df.word_type == "english"]
        already = clean.argmax(1)[en.source_idx.values] == en.target_idx.values
        r["english_success"] = {"rate": float(en.hit.mean()), "n": int(len(en)),
                                "clean_already_target": int(already.sum()),
                                "switch_rate_from_clean": float(((en.hit.values == 1) & ~already).mean())}
        res[key] = r
        print(key, "done", flush=True)
    with open(os.path.join(rb.OUT, "data", "revision_checks.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
