"""Step 3: the report's tables and figures, and a check of every number in the report and slides.

python3 code/results.py         tables, figures, then the check (writes output/claims_check.csv)
python3 code/results.py check   only the check; exits with status 1 if any number does not match
"""
import itertools, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "code")
import prepare as P

pd.set_option("display.width", 200)
T = Path("output")


def report_tables():
    cap = pd.read_csv("data/final/capture_histories_default.csv")
    print("Table 3: pairwise overlap between lists")
    name = {"V": "Vendors", "G": "Governments", "C": "Labs", "M": "Media"}
    rows = []
    for a, b in itertools.combinations("VGCM", 2):
        shared = int(((cap[a] == 1) & (cap[b] == 1)).sum()); smaller = int(min(cap[a].sum(), cap[b].sum()))
        rows.append((f"{name[a]}--{name[b]}", shared, smaller, f"{100 * shared / smaller:.0f}%"))
    print(pd.DataFrame(rows, columns=["pair", "shared", "smaller list", "shared/smaller"]).sort_values("shared", ascending=False).to_string(index=False))

    print("\nTable 5: cited sources by list")
    src = pd.read_csv("data/interim/source_machine.csv")
    cc = pd.read_csv("data/interim/cc_status.csv")
    usable = set(cc[(cc.status == "hit") & (cc.text_chars > 300)].source_id)
    src["with_text"] = src.source_id.isin(usable)
    t = src.groupby("channel").agg(urls=("source_id", "size"), with_text=("with_text", "sum"), original=("original_machine", "sum"))
    print(t.to_string()); print("total", t.sum().to_dict(), "domains", src.domain.nunique())

    print("\nTable 9: coverage (%) of 95% intervals, log-linear / latent-class generator")
    sim = pd.read_csv(T / "simulation_calibrated.csv")
    w = sim.pivot_table(index=["stratum", "estimator"], columns="generator", values="coverage_pct")
    w["ll / lc"] = w.loglinear.astype(int).astype(str) + " / " + w.latentclass.astype(int).astype(str)
    print(w["ll / lc"].unstack("estimator")[["mixture", "dga", "floor"]].to_string())

    print("\nTable 12: estimability of the 16 groups")
    print(pd.read_csv("data/final/estimable_strata_d47.csv").to_string(index=False))

    print("\nTable 13: linkage threshold")
    cv = pd.read_csv(T / "pair_scorer_cv.csv"); cv = cv[(cv.train == "human+llm") & cv.tau.isin([0.3, 0.5, 0.8])]
    sens = pd.read_csv(T / "sensitivity.csv").set_index("run")
    run = {0.3: "r03_loose", 0.5: "r01_default", 0.8: "r02_strict"}
    for r in cv.itertuples():
        s = sens.loc[run[r.tau]]
        ops = pd.read_csv(f"data/final/clusters_s{r.tau}.csv").op_id.nunique()
        print(f"tau {r.tau}: P {r.precision:.2f} R {r.recall:.2f} F1 {r.f1:.2f} operations {ops:,} "
              f"delta {s.delta_med:+.3f} [{s.delta_lo:+.3f}, {s.delta_hi:+.3f}]")


def figures():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    ours, gray, blue = "#C8691C", "#8A8F98", "#2E6DB4"
    Path("report/figures").mkdir(parents=True, exist_ok=True)
    d = pd.read_csv("data/final/capture_histories_default.csv")
    name = {"V": "Vendors", "G": "Governments", "C": "Labs", "M": "Media"}
    d["pat"] = d.apply(lambda r: " + ".join(name[c] for c in "VGCM" if r[c] == 1), axis=1)
    d["k"] = d[list("VGCM")].sum(axis=1)
    p = d.groupby(["pat", "k"]).size().reset_index(name="n").sort_values("n")
    p["pat"] = p.apply(lambda r: r.pat + " only" if r.k == 1 else r.pat, axis=1)
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.barh(p.pat, p.n, color=[blue if k == 1 else ours for k in p.k], height=0.7)
    for i, n in enumerate(p.n):
        ax.text(n + 4, i, str(n), va="center", fontsize=7)
    ax.set_xlabel("Operations (default linkage, n = %d)" % len(d)); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, p.n.max() * 1.15)
    fig.tight_layout(); fig.savefig("report/figures/capture_patterns.pdf"); plt.close(fig)

    s = pd.read_csv(T / "sensitivity.csv"); f = json.load(open(T / "findings.json"))
    lab = {"r01_default": "Single linkage (no imputation)", "r02_strict": "Strict linkage (0.8)", "r03_loose": "Loose linkage (0.3)",
           "r06_dga_only": "dga only", "r07_lcmcr_only": "LCMCR only", "r11_no_contested": "Exclude contested attributions",
           "r12a_flat_prior": "Flat prior on N", "r12b_delta1": "dga prior delta = 1", "r14_media_notext_MAR": "Untexted news imputed (MAR)"}
    rows = [("Primary: 20 imputation versions", *f["H2_delta"], True)]
    rows += [(lab[r.run], r.delta_lo, r.delta_med, r.delta_hi, False) for r in s.itertuples() if r.run in lab]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.axvspan(-0.05, 0.05, color="#DCE7F5", zorder=0); ax.axvline(0, color="#14213D", lw=0.8)
    for i, (n, lo, m, hi, prim) in enumerate(rows[::-1]):
        c = ours if prim else gray
        ax.plot([lo, hi], [i, i], color=c, lw=2); ax.plot(m, i, "o", color=c, ms=4.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlabel("Change in Big Four share (corrected minus observed)", fontsize=7); ax.set_xlim(-0.10, 0.06); ax.tick_params(axis="y", length=0)
    fig.tight_layout(); fig.savefig("report/figures/sensitivity.pdf"); plt.close(fig)
    print("figures -> report/figures/")


def _gold_pairs():
    H = pd.read_csv("data/interim/pair_scorer_oof.csv")
    nb = H.band.value_counts().to_dict()
    w = np.array([P.OLD_N[b] / nb[b] for b in H.band])
    return H, nb, w, H.y.to_numpy(float)


def linkage_baselines():
    """Table 6: every method as a 0/1 decision at 0.5 on the same 118 human-labelled pairs, band weights, bootstrap."""
    H, nb, w, y = _gold_pairs()

    def prf(i, pred):
        tp = (w[i] * y[i] * pred[i]).sum(); fp = (w[i] * (1 - y[i]) * pred[i]).sum(); fn = (w[i] * y[i] * (1 - pred[i])).sum()
        p = tp / (tp + fp) if tp + fp else np.nan; r = tp / (tp + fn) if tp + fn else np.nan
        return p, r, (2 * p * r / (p + r) if p + r else np.nan)

    def evaluate(pred, name):
        rng = np.random.default_rng(1)
        bs = [prf(np.concatenate([rng.choice(np.where(H.band == b)[0], (H.band == b).sum()) for b in nb]), pred)[2] for _ in range(1000)]
        p, r, f = prf(np.arange(len(y)), pred); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        print(f"{name:45s} P {p:.2f} R {r:.2f} F1 {f:.2f} [{lo:.2f}, {hi:.2f}]")
        return dict(method=name, precision=p, recall=r, f1=f, f1_lo=lo, f1_hi=hi)

    F = pd.read_parquet(P.FEAT).set_index("pair_id").reindex(H.pair_id)
    o = pd.read_parquet("data/interim/pair_predictions_splink_run1.parquet")
    run1 = {P.key(a, b): p for a, b, p in zip(o.record_id_l, o.record_id_r, o.match_probability)}
    p2 = pd.read_parquet("data/interim/pair_predictions.parquet")
    run2 = {P.key(a, b): float(x) for a, b, x in zip(p2.record_id_l, p2.record_id_r, p2.match_probability)}
    for a, b in P.within_frame_rules():
        run2[P.key(a, b)] = 1.0
    nt = pd.read_csv("data/interim/pair_scorer_oof_notext.csv").set_index("pair_id").oof.reindex(H.pair_id).to_numpy()
    rows = [evaluate(((F.url_shared >= 1) & (F.actor_same == 1)).astype(float).to_numpy(), "B1 Deterministic rule (shared URL + actor)"),
            evaluate(np.array([run1.get(p, 0) >= .5 for p in H.pair_id], float), "B2 Splink unsupervised (link+dedupe)"),
            evaluate(np.array([run2.get(p, 0) >= .5 for p in H.pair_id], float), "B3 Splink + gold-recalibrated (link only)"),
            evaluate((nt >= .5).astype(float), "Ours w/o source text (ablation)"),
            evaluate((H.oof >= .5).astype(float).to_numpy(), "Ours: supervised scorer + source text")]
    pd.DataFrame(rows).to_csv(T / "linkage_baselines.csv", index=False)
    for name, s in (("without text", nt), ("with text", H.oof.to_numpy())):
        print(f"AUC {name}: unweighted {roc_auc_score(y, s):.3f}, band-weighted {roc_auc_score(y, s, sample_weight=w):.3f}")


def report_extras():
    """Linkage over 5 seeds, largest cluster under connected components vs average linkage, multi-dataset case."""
    import networkx as nx
    out = {}
    f = pd.read_parquet(P.FEAT)
    cols = P.X_COLS + P.X_TEXT
    lab = P.labelled(f); H = lab[lab.src == "human"].reset_index(drop=True); C = lab[lab.src == "llm"]
    nb = H.band.value_counts().to_dict(); w = np.array([P.OLD_N[b] / nb[b] for b in H.band]); y = H.y.to_numpy(float)
    rows = []; t0 = time.time()
    for seed in [11, 22, 33, 44, 55]:
        oof = np.zeros(len(H))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(H, H.y):
            m = P.model().fit(pd.concat([H.iloc[tr], C])[cols], pd.concat([H.iloc[tr], C]).y)
            oof[te] = m.predict_proba(H.iloc[te][cols])[:, 1]
        p, r, f1 = P.wmetrics(y, w, oof, 0.5)
        rows.append(dict(seed=seed, precision=p, recall=r, f1=f1, auc=roc_auc_score(y, oof, sample_weight=w)))
    R = pd.DataFrame(rows); out["linkage_seeds"] = R.round(4).to_dict("records")
    out["linkage_seed_summary"] = {k: [round(R[k].mean(), 3), round(R[k].std(ddof=1), 3)] for k in ["precision", "recall", "f1", "auc"]}
    out["scorer_seconds_per_crossfit"] = round((time.time() - t0) / 5, 2)
    s = P.scored(); e = s[s.p >= 0.5]
    g = nx.Graph(); g.add_edges_from(zip(e.a, e.b))
    big = sorted(nx.connected_components(g), key=len, reverse=True)[0]
    rec = pd.read_csv("data/interim/records.csv", dtype=str).fillna("").set_index("record_id")
    out["connected_components_largest"] = len(big)
    out["connected_components_largest_actors"] = rec.loc[[r for r in big if r in rec.index], "actor_canonical"].value_counts().head(4).to_dict()
    cl = pd.read_csv("data/final/clusters_s0.5.csv", dtype=str)
    out["average_linkage_largest"] = int(cl.op_id.value_counts().max())
    cap = pd.read_csv("data/final/capture_histories_default.csv")
    cap["nframes"] = cap.frames.str.count(";") + 1
    c = cap.sort_values(["nframes", "n_records", "n_sources"], ascending=False).iloc[0]
    out["case"] = {"op_id": c.op_id, "frames": c.frames, "n_records": int(c.n_records), "n_sources": int(c.n_sources),
                   "perp": c.perp_state, "stratum": c.stratum, "capture": {k: int(c[k]) for k in "VGCM"},
                   "records": [{"id": i, "name": rec.loc[i, "name"][:90], "start": rec.loc[i, "start_date"]} for i in cl[cl.op_id == c.op_id].record_id]}
    json.dump(out, open(T / "report_extras.json", "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("linkage_seed_summary", "connected_components_largest", "average_linkage_largest")}))


def coding_reliability():
    """Table 7. CSIS machine codes are those checked blind, before rule revision 2 (data/interim/csis_coded_v1.csv)."""
    def boot(a, b, reps=2000, seed=1):
        rng = np.random.default_rng(seed); a = np.asarray(a); b = np.asarray(b); ks = []
        for _ in range(reps):
            i = rng.integers(0, len(a), len(a))
            if len(set(a[i])) > 1 and len(set(b[i])) > 1:
                ks.append(cohen_kappa_score(a[i], b[i]))
        return np.percentile(ks, [2.5, 97.5])
    kap = {}
    c = pd.read_csv("data/interim/csis_coded_v1.csv", dtype=str).fillna("")
    g = pd.read_csv("data/labels/csis_llm_gold.csv", dtype=str).fillna("")
    x = g.merge(c[["item_id", "csis_state", "perp_states"]], on="item_id")
    x = x[x.csis_state.isin(["0", "1"])]
    lo, hi = boot(x.llm_state, x.csis_state)
    both = x[(x.llm_state == "1") & (x.csis_state == "1")]
    kap["CSIS"] = cohen_kappa_score(x.llm_state, x.csis_state)
    print(f"CSIS: n={len(x)} acc={(x.llm_state == x.csis_state).mean():.3f} kappa={kap['CSIS']:.3f} [{lo:.2f}, {hi:.2f}]; "
          f"perpetrator agreement {(both.llm_perp == both.perp_states).sum()}/{len(both)}")
    for name, f in (("TF-IDF classifier", "data/interim/media_pred.csv"), ("Sourcing cues", "data/interim/media_pred_cues.csv")):
        p = pd.read_csv(f, dtype=str); p = p[p.prediction_type == "out_of_fold"]
        lo, hi = boot(p.label, p.pred_label)
        kap[name] = cohen_kappa_score(p.label, p.pred_label)
        print(f"News, {name}: n={len(p)} kappa={kap[name]:.3f} [{lo:.2f}, {hi:.2f}]")
    return kap


def check():
    rows = []

    def ck(where, claim, printed, value, fmt):
        shown = fmt(value)
        rows.append(dict(where=where, claim=claim, printed=str(printed), recomputed=shown, ok=str(printed) == shown))

    pct0 = lambda x: f"{100 * x:.0f}%"
    f2 = lambda x: f"{x:.2f}"
    f3 = lambda x: f"{x:.3f}"
    num = lambda x: f"{int(round(x)):,}"
    sgn3 = lambda x: f"{x:+.3f}"
    ci2 = lambda t: f"[{t[0]:.2f}, {t[1]:.2f}]"

    rec = pd.read_csv("data/interim/records.csv", dtype=str)
    for frame, n in [("EUR", "479"), ("CSIS", "410"), ("CFR", "340"), ("DCID", "335"), ("CIV", "44")]:
        ck("slide 2 / Table 2", f"records from {frame}", n, (rec.frame == frame).sum(), num)
    ck("slide 2 / Table 2", "records in total", "1,608", len(rec), num)
    ck("report Sec. 4", "records attributed to the Big Four", "1,264", (rec.perp_bloc == "BIG4").sum(), num)
    cl = pd.read_csv("data/final/clusters_s0.5.csv", dtype=str)
    ck("slide 1 / Table 2", "operations at default linkage (tau 0.5)", "1,235", cl.op_id.nunique(), num)
    cap = pd.read_csv("data/final/capture_histories_default.csv")
    nocap = pd.read_csv("data/final/no_original_capture_default.csv")
    ops = pd.concat([cap, nocap])
    ck("slide 1", "share of operations attributed to the Big Four", "78%", (ops.bloc == "BIG4").mean(), pct0)
    ck("report Sec. 4", "share of operations attributed to the Big Four (1 decimal)", "77.9%",
       (ops.bloc == "BIG4").mean(), lambda x: f"{100 * x:.1f}%")
    ck("slide 2", "actor aliases (MITRE ATT&CK + MISP + hand)", "2,586",
       len(pd.read_csv("data/labels/actor_alias_table.csv")) + len(pd.read_csv("data/labels/actor_alias_hand.csv")), num)
    src = pd.read_csv("data/interim/source_urls.csv")
    ck("slide 2 / Table 5", "cited source URLs, each coded to a channel", "2,748", len(src), num)
    ck("Table 5", "media URLs", "1,858", (src.channel == "M").sum(), num)
    cc = pd.read_csv("data/interim/cc_status.csv")
    ck("report Sec. 5.2", "sources looked up in Common Crawl (all except non-evidence links)", "2,567", cc.source_id.nunique(), num)
    usable = set(cc[(cc.status == "hit") & (cc.text_chars > 300)].source_id)
    ck("slide 2 / Table 5", "sources with usable archived text (>300 characters)", "1,436", len(usable), num)
    ck("slide 2", "share of looked-up sources with usable text", "56%", len(usable) / cc.source_id.nunique(), pct0)
    ck("slide 8", "share of looked-up sources without usable text", "44%", 1 - len(usable) / cc.source_id.nunique(), pct0)
    ck("slide 2 / Table 5", "news articles with usable text", "1,016", src[src.source_id.isin(usable) & (src.channel == "M")].shape[0], num)
    ck("slide 2 / Def. 4", "strata (victim type x income x bloc)", "16", ops.stratum.dropna().nunique(), str)

    ck("slide 3", "operations with at least one original capture", "685", len(cap), num)
    k = cap[P.CH].sum(axis=1)
    ck("slide 3", "captured operations seen by one channel", "83%", (k == 1).mean(), pct0)
    ck("slide 3", "operations seen by 2+ channels without media", "54", (cap[["V", "G", "C"]].sum(axis=1) >= 2).sum(), num)
    ck("slide 3", "operations seen by 2+ channels with media", "117", (k >= 2).sum(), num)
    ck("slide 3", "vendor-documented operations", "414", cap.V.sum(), num)
    ck("slide 3", "vendor-documented operations also documented by labs", "7", ((cap.V == 1) & (cap.C == 1)).sum(), num)
    ck("slide 3", "government-documented operations also documented by labs", "1", ((cap.G == 1) & (cap.C == 1)).sum(), num)
    h4 = pd.read_csv(T / "h4_vc_logor.csv").set_index("group")
    ck("Table 4", "pooled vendor-lab log odds ratio", "-2.70", h4.loc["pooled", "log_or"], f2)
    ck("report Sec. 4", "operations with no original capture", "550", len(nocap), num)
    ck("report Sec. 4", "operations that could be grouped into a stratum", "591", cap.stratum.notna().sum(), num)

    ck("slide 5", "human-labelled pairs used for evaluation", "118", len(pd.read_csv("data/interim/pair_scorer_oof.csv")), num)
    lb = pd.read_csv(T / "linkage_baselines.csv")
    get = lambda s: lb[lb.method.str.startswith(s)].iloc[0]
    for name, key, p, r, f in [("deterministic rule", "B1", "0.60", "0.14", "0.22"),
                               ("Splink unsupervised", "B2", "0.51", "0.60", "0.55"),
                               ("Splink + recalibration", "B3", "0.53", "0.34", "0.42"),
                               ("ours: scorer + text", "Ours:", "0.78", "0.46", "0.58"),
                               ("ours without source text", "Ours w/o", "0.57", None, "0.51")]:
        row = get(key)
        ck("slide 6 / Table 6", f"{name}: precision", p, row.precision, f2)
        if r: ck("slide 6 / Table 6", f"{name}: recall", r, row.recall, f2)
        ck("slide 6 / Table 6", f"{name}: F1", f, row.f1, f2)
    ck("Table 6", "ours: F1 95% interval", "[0.40, 0.80]", (get("Ours:").f1_lo, get("Ours:").f1_hi), ci2)
    ck("Table 6", "Splink unsupervised: F1 95% interval", "[0.40, 0.72]", (get("B2").f1_lo, get("B2").f1_hi), ci2)
    ex = json.load(open(T / "report_extras.json"))
    pm = lambda t: f"{t[0]:.3f} +- {t[1]:.3f}"
    ck("report Sec. 6.2", "F1 over 5 seeds (mean, s.d.)", "0.569 +- 0.018", ex["linkage_seed_summary"]["f1"], pm)
    ck("report Sec. 6.2", "precision over 5 seeds (mean, s.d.)", "0.754 +- 0.019", ex["linkage_seed_summary"]["precision"], pm)
    ck("report Sec. 6.6", "largest group, connected components", "20", ex["connected_components_largest"], str)
    ck("report Sec. 6.6", "largest group, average linkage", "7", ex["average_linkage_largest"], str)
    for tau, n in [("0.3", "1,027"), ("0.5", "1,235"), ("0.8", "1,448")]:
        ck("Table 13", f"operations at tau {tau}", n, pd.read_csv(f"data/final/clusters_s{tau}.csv", dtype=str).op_id.nunique(), num)

    kap = coding_reliability()
    ck("slide 5 / Table 7", "CSIS attribution kappa", "0.86", kap["CSIS"], f2)
    ck("slide 5 / Table 7", "news originality kappa, sourcing-cue model", "0.58", kap["Sourcing cues"], f2)
    ck("slide 5 / Table 7", "news originality kappa, word-frequency classifier", "0.30", kap["TF-IDF classifier"], f2)
    mg = pd.read_csv("data/labels/media_gold.csv")
    ck("report Sec. 4", "news articles in the gold sample", "120", len(mg), num)
    ck("report Sec. 4", "gold news articles with original evidence", "27", (mg.original_gold == 1).sum(), num)

    sim = pd.read_csv(T / "simulation_calibrated.csv")
    ck("slide 5", "simulated tables (strata x generators x replicates)", "600",
       sim.stratum.nunique() * sim.generator.nunique() * sim.n_reps.iloc[0], num)
    sim["abs_bias"] = sim.bias_pct.abs()
    g = sim.groupby("estimator")
    for est, cov, ab, rm in [("floor", "64%", "23%", "35%"), ("lcmcr", "76%", "26%", "32%"),
                             ("dga", "82%", "23%", "33%"), ("mixture", "82%", "24%", "31%")]:
        ck("slide 6 / Table 8", f"{est}: coverage", cov, g.coverage_pct.mean()[est] / 100, pct0)
        ck("slide 6 / Table 8", f"{est}: mean |bias|", ab, g.abs_bias.mean()[est] / 100, pct0)
        ck("slide 6 / Table 8", f"{est}: RMSE", rm, g.rmse_pct.mean()[est] / 100, pct0)
    mix = sim[sim.estimator == "mixture"]
    ck("slide 5", "strata where mixture coverage >= 85% under both generators", "4", (mix.groupby("stratum").coverage_pct.min() >= 85).sum(), str)
    ck("report Sec. 6.2", "simulated tables on which estimation failed", "7", mix.n_failed.sum(), str)

    fd = json.load(open(T / "findings.json"))
    ck("slide 6 / Table 11", "observed Big Four share, estimable strata", "0.940", fd["H2_S_obs_estimable"], f3)
    ck("slide 6 / Table 11", "corrected Big Four share (median)", "0.944", fd["H2_S_estimable"][1], f3)
    ck("slide 5", "change in share, median", "+0.004", fd["H2_delta"][1], sgn3)
    ck("slides 5-6 / Table 11", "change in share, 95% interval", "[-0.078, +0.022]", fd["H2_delta"], lambda t: f"[{t[0]:+.3f}, {t[2]:+.3f}]")
    ck("slides 5-6", "change in share, 90% interval", "[-0.051, +0.020]", fd["H2_delta_90"], lambda t: f"[{t[0]:+.3f}, {t[1]:+.3f}]")
    ck("report Sec. 6.2", "pre-specified decision", "inconclusive", fd["H2_decision"], str)
    ck("Table 11", "observed share, all 16 strata", "0.773", fd["H2_S_obs_all"], f3)
    ck("Table 11", "corrected share, all strata at face value", "0.815", fd["H2_S_all_weight1"][1], f3)
    ck("Table 11", "corrected share, all strata scaled", "0.784", fd["H2_S_all_maxweight"][1], f3)
    cov = pd.read_csv(T / "coverage_by_stratum.csv")
    est = cov[cov.estimable == 1]
    ck("slide 8 / Table 10", "estimable strata", "6", len(est), str)
    ck("report Sec. 6.2", "captured operations in estimable strata", "438", cap[cap.stratum.isin(est.stratum)].shape[0], num)
    ck("report Sec. 6.2", "pooled coverage, estimable strata", "0.72", est.n_obs_med.sum() / est.N_med.sum(), f2)
    d = pd.read_csv(T / "single_run_summary.csv")
    big = d.stratum.str.endswith("BIG4")
    ck("slide 6", "single run: observed share", "0.954", d.n_mse[big].sum() / d.n_mse.sum(), f3)
    ck("slide 6", "single run: Chapman", "0.967", d.chapman[big].sum() / d.chapman.sum(), f3)
    ck("slide 6", "single run: independence floor", "0.968", d.floor_est[big].sum() / d.floor_est.sum(), f3)

    sens = pd.read_csv(T / "sensitivity.csv").set_index("run")
    ck("slide 7", "estimable strata without the media channel", "0", sens.loc["r04_dropM", "n_estimable"], lambda x: str(int(x)))
    ck("slide 7", "95% interval width, primary (20 versions)", "0.10", fd["H2_delta"][2] - fd["H2_delta"][0], f2)
    ck("slide 7", "95% interval width, single linkage (no imputation)", "0.03",
       sens.loc["r01_default", "delta_hi"] - sens.loc["r01_default", "delta_lo"], f2)
    ck("slide 7", "sensitivity runs whose median change is below zero", "0", (sens.drop(index="r04_dropM").delta_med < 0).sum(), str)

    out = pd.DataFrame(rows)
    out.to_csv(T / "claims_check.csv", index=False)
    pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 500)
    print(out[["where", "claim", "printed", "recomputed", "ok"]].to_string(index=False))
    print(f"\n{out.ok.sum()} of {len(out)} checks pass")
    return bool(out.ok.all())


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        for step in (linkage_baselines, report_extras, figures, report_tables):
            print(f"\n== {step.__name__}"); step()
        print("\n== check")
    sys.exit(0 if check() else 1)
