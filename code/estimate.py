"""Step 2: stratum tables -> population estimates, Big Four share, sensitivity runs, simulation study.

python3 code/estimate.py            run every stage in order
python3 code/estimate.py STAGE ...  run single stages
"""
import csv, itertools, json, math, subprocess, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from prepare import CH, build_captures, machine_original, stratum_tables, _capture_ctx, _sim_warning

R = ["Rscript", "code/estimate.R"]

def estimate():
    tj = pd.read_csv("data/final/stratum_tables_joint.csv")
    for m in range(1, 21):
        d = Path(f"work/draws/joint_{m:02d}"); d.mkdir(parents=True, exist_ok=True)
        tj[tj.version == m].drop(columns="version").to_csv(d / "table.csv", index=False)
        subprocess.run(R + ["estimate", str(d / "table.csv"), str(d), "1"], check=True)
    subprocess.run(R + ["estimate", "data/final/stratum_tables_default.csv", "work/draws/default", "1"], check=True)
    Path("output").mkdir(exist_ok=True)
    pd.read_csv("work/draws/default/summary.csv").to_csv("output/single_run_summary.csv", index=False)


def findings():
    rng = np.random.default_rng(20261122)
    W, PER = 20, 200
    INFO = pd.read_csv("data/final/stratum_info_joint.csv")
    EST = list(pd.read_csv("data/final/estimable_strata_d47.csv").query("estimable_d47 == 1").stratum)
    bloc = lambda s: s.split("_")[-1]
    rows = []
    for w in range(1, W + 1):
        info = INFO[INFO.world == w].set_index("stratum")
        dd = {}
        for s in EST:
            f = Path(f"work/draws/joint_{w:02d}/{s}_mix.csv")
            if f.exists():
                dd[s] = rng.choice(pd.read_csv(f).N.to_numpy(), PER, replace=True)
        for i in range(PER):
            r = {"world": w}
            for s in info.index:
                n = info.loc[s, "n_obs"]
                r[f"n_{s}"] = n
                r[f"N_{s}"] = max(dd[s][i], n) if s in dd else np.nan
            rows.append(r)
    D = pd.DataFrame(rows)
    strata = sorted({c[2:] for c in D.columns if c.startswith("n_")})
    est = [s for s in strata if s in EST and D[f"N_{s}"].notna().mean() > 0.5]
    for s in est:
        miss = D[f"N_{s}"].isna()
        if miss.any():
            pool = D.loc[~miss, f"N_{s}"].to_numpy()
            D.loc[miss, f"N_{s}"] = np.maximum(rng.choice(pool, miss.sum()), D.loc[miss, f"n_{s}"])
    non = [s for s in strata if s not in est]
    q = lambda x, a=(2.5, 50, 97.5): np.percentile(x, a)
    cov = []
    for s in strata:
        n = D[f"n_{s}"].to_numpy()
        if s in est:
            N = D[f"N_{s}"].to_numpy(); c = n / N
            cov.append(dict(stratum=s, n_obs_med=np.median(n), N_med=np.median(N), N_lo=q(N)[0], N_hi=q(N)[2],
                            coverage_med=np.median(c), coverage_lo=q(c)[0], coverage_hi=q(c)[2], weight_med=np.median(N / n), estimable=1))
        else:
            cov.append(dict(stratum=s, n_obs_med=np.median(n), estimable=0))
    C = pd.DataFrame(cov); Path("output").mkdir(parents=True, exist_ok=True)
    C.to_csv("output/coverage_by_stratum.csv", index=False)
    big = [s for s in est if bloc(s) == "BIG4"]
    S = D[[f"N_{s}" for s in big]].sum(axis=1) / D[[f"N_{s}" for s in est]].sum(axis=1)
    Sobs = D[[f"n_{s}" for s in big]].sum(axis=1) / D[[f"n_{s}" for s in est]].sum(axis=1)
    delta = S - Sobs
    out = {"H2_S_obs_estimable": float(np.median(Sobs)), "H2_S_estimable": q(S).tolist(), "H2_delta": q(delta).tolist(),
           "H2_delta_90": q(delta, (5, 95)).tolist()}
    wmax = {b: C[(C.estimable == 1) & (C.stratum.map(bloc) == b)].weight_med.max() for b in ("BIG4", "OTHER")}
    for name, f in (("weight1", lambda s: 1.0), ("maxweight", lambda s: wmax[bloc(s)])):
        num = D[[f"N_{s}" for s in big]].sum(axis=1) + sum(D[f"n_{s}"] * f(s) for s in non if bloc(s) == "BIG4")
        den = D[[f"N_{s}" for s in est]].sum(axis=1) + sum(D[f"n_{s}"] * f(s) for s in non)
        allobs = sum(D[f"n_{s}"] for s in strata if bloc(s) == "BIG4") / sum(D[f"n_{s}"] for s in strata)
        out[f"H2_S_all_{name}"] = q(num / den).tolist(); out[f"H2_delta_all_{name}"] = q(num / den - allobs).tolist()
        out["H2_S_obs_all"] = float(np.median(allobs))
    hi95 = out["H2_delta"][2]; lo90, hi90 = out["H2_delta_90"]
    out["H2_decision"] = "supported" if hi95 < 0 else ("robust null" if lo90 >= -.05 and hi90 <= .05 else "inconclusive")

    def pooled(group):
        g = [s for s in est if group(s)]
        return (D[[f"n_{s}" for s in g]].sum(axis=1) / D[[f"N_{s}" for s in g]].sum(axis=1)) if g else None
    h1 = {}
    for name, a, b in (("a_CIVNH_lt_GOVH", lambda s: s.startswith("CIV_NH"), lambda s: s.startswith("GOV_H")),
                       ("b_CIV_lt_nonCIV", lambda s: s.startswith("CIV_"), lambda s: not s.startswith("CIV_")),
                       ("c_NH_lt_H", lambda s: "_NH_" in s, lambda s: "_H_" in s)):
        ca, cb = pooled(a), pooled(b)
        h1[name] = None if ca is None or cb is None else float((ca < cb).mean())
    out["H1_probabilities"] = h1
    out["H1_decision"] = "not testable (no estimable CIV_NH stratum)" if h1["a_CIVNH_lt_GOVH"] is None else \
        ("supported" if all(v is not None and v > .95 for v in h1.values()) else "not supported")
    w = C[C.estimable == 1].set_index("stratum")
    wi = np.repeat(w.weight_med.to_numpy(), w.n_obs_med.round().astype(int).to_numpy())
    out["ESS_estimable"] = float(wi.sum() ** 2 / (wi ** 2).sum()); out["n_estimable"] = int(len(wi))
    top = w.weight_med.idxmax()
    rest = [s for s in est if s != top]; bigr = [s for s in rest if bloc(s) == "BIG4"]
    out["H2_S_without_" + top] = float(np.median(D[[f"N_{s}" for s in bigr]].sum(axis=1) / D[[f"N_{s}" for s in rest]].sum(axis=1)))
    Path("output/findings.json").write_text(json.dumps(out, indent=1, default=float))
    print(C.round(3).to_string(index=False)); print(json.dumps(out, indent=1, default=float))


def h3():
    caps = pd.read_csv("data/final/capture_histories_default.csv")
    rec = pd.read_csv("data/interim/records.csv", dtype=str).fillna("").set_index("record_id")
    cl = pd.read_csv("data/final/clusters_s0.5.csv", dtype=str)
    ov = {op: Counter(x for x in rec.loc[[r for r in g.record_id if r in rec.index], "overt"] if x in ("0", "1")).most_common(1)
          for op, g in cl.groupby("op_id")}
    caps["overt"] = caps.op_id.map(lambda o: ov.get(o)[0][0] if ov.get(o) else "")
    d = caps[(caps.overt != "") & (caps.victim_type4.fillna("") != "")].copy()
    d["stratum"] = d.victim_type4 + "_overt" + d.overt
    t, info = stratum_tables(d); est = info[info.estimable_d47 == 1].stratum
    out = Path("work/sens/h3"); out.mkdir(parents=True, exist_ok=True)
    t[t.stratum.isin(est)].to_csv(out / "tab.csv", index=False)
    subprocess.run(R + ["estimate", str(out / "tab.csv"), str(out), "1"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rng = np.random.default_rng(3); n = info.set_index("stratum").n_obs
    N = {s: np.maximum(rng.choice(pd.read_csv(out / f"{s}_mix.csv").N.to_numpy(), 4000), n[s]) for s in est if (out / f"{s}_mix.csv").exists()}
    ovs = [s for s in N if s.endswith("overt1")]
    if not ovs or len(ovs) == len(N):
        print("H3 not testable: estimable strata", list(N)); return
    S = sum(N[s] for s in ovs) / sum(N.values()); So = sum(n[s] for s in ovs) / sum(n[s] for s in N)
    dl = S - So; lo, md, hi = np.percentile(dl, [2.5, 50, 97.5]); l9, h9 = np.percentile(dl, [5, 95])
    dec = "supported" if (hi < 0 or lo > 0) else ("robust null" if l9 >= -.05 and h9 <= .05 else "inconclusive")
    print(f"overt share observed {So:.3f}, corrected {np.median(S):.3f}; delta {md:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {dec}")
    pd.DataFrame([dict(obs=So, corrected=np.median(S), delta=md, lo=lo, hi=hi, lo90=l9, hi90=h9, decision=dec, strata=";".join(N))]).to_csv(
        "output/h3_severity.csv", index=False)


def sensitivity():
    out_dir = Path("work/sens"); out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261122)
    bloc = lambda s: s.split("_")[-1]

    def tables_for(caps, name, drop=()):
        d = caps[caps.stratum.notna() & (caps.stratum != "")].copy()
        for c in drop:
            d[c] = 0
        d = d[d[CH].sum(axis=1) > 0]
        t, info = stratum_tables(d)
        t[t.stratum.isin(info[info.estimable_d47 == 1].stratum)].to_csv(out_dir / f"{name}_tab.csv", index=False)
        return info

    def run_r(name, tab, lcm="1", prior="default"):
        subprocess.run(R + ["estimate", str(out_dir / f"{tab}_tab.csv"), str(out_dir / name), lcm, prior], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def share(name, info, model="mix"):
        est = list(info[info.estimable_d47 == 1].stratum)
        n = info.set_index("stratum").n_obs
        if model == "floor":
            sm = pd.read_csv(out_dir / name / "summary.csv").set_index("stratum")
            N = {s: np.full(4000, max(sm.loc[s, "floor_est"], n[s])) for s in est if s in sm.index}
        else:
            N = {}
            for s in est:
                f = out_dir / name / f"{s}_{model}.csv"
                if f.exists():
                    N[s] = np.maximum(rng.choice(pd.read_csv(f).N.to_numpy(), 4000), n[s])
        if not N:
            return dict(run=name, n_estimable=0, decision="no estimable stratum")
        big = [s for s in N if bloc(s) == "BIG4"]
        S = sum(N[s] for s in big) / sum(N.values())
        Sobs = sum(n[s] for s in big) / sum(n[s] for s in N)
        d = S - Sobs
        lo95, md, hi95 = np.percentile(d, [2.5, 50, 97.5]); lo90, hi90 = np.percentile(d, [5, 95])
        dec = "supported" if hi95 < 0 else ("robust null" if lo90 >= -.05 and hi90 <= .05 else "inconclusive")
        return dict(run=name, n_estimable=len(N), S_obs=Sobs, S_med=np.median(S), delta_med=md, delta_lo=lo95, delta_hi=hi95,
                    delta90_lo=lo90, delta90_hi=hi90, decision=dec)

    base = pd.read_csv("data/final/capture_histories_default.csv")
    runs = {"r01_default": (base, ()), "r02_strict": (pd.read_csv("data/final/capture_histories_strict.csv"), ()),
            "r03_loose": (pd.read_csv("data/final/capture_histories_loose.csv"), ()), "r04_dropM": (base, ("M",))}
    rec = pd.read_csv("data/interim/records.csv", dtype=str).fillna("")
    cl = pd.read_csv("data/final/clusters_s0.5.csv", dtype=str)
    contested = set(cl[cl.record_id.isin(rec[rec.attribution_contested == "1"].record_id)].op_id)
    runs["r11_no_contested"] = (base[~base.op_id.isin(contested)], ())
    _, _, sm = _capture_ctx()
    texted = set(pd.read_csv("data/interim/media_pred_cues.csv", dtype=str).item_id)
    o = machine_original(); rr = np.random.default_rng(7)
    for s, ch in sm.channel.items():
        if ch == "M" and s not in texted:
            o[s] = int(rr.random() < 8 / 92)   # gold rate P(original | machine 0, news)
    d14 = build_captures(cl, o); runs["r14_media_notext_MAR"] = (d14[d14.captured == 1], ())
    rows, infos = [], {}
    for name, (caps, drop) in runs.items():
        infos[name] = tables_for(caps, name, drop); run_r(name, name)
        rows.append(share(name, infos[name])); print(rows[-1])
    for name, model in (("r06_dga_only", "dga"), ("r07_lcmcr_only", "lcm"), ("r08_floor_only", "floor")):
        r = share("r01_default", infos["r01_default"], model); r["run"] = name; rows.append(r); print(r)
    for name, prior in (("r12a_flat_prior", "flat"), ("r12b_delta1", "delta1")):
        run_r(name, "r01_default", lcm="0", prior=prior)
        rows.append(share(name, infos["r01_default"], "dga")); print(rows[-1])
    res = pd.DataFrame(rows)
    res.to_csv("output/sensitivity.csv", index=False)
    print(res.round(3).to_string(index=False))


def _logor(d):
    a = ((d.V == 1) & (d.C == 1)).sum() + .5; b = ((d.V == 1) & (d.C == 0)).sum() + .5
    c = ((d.V == 0) & (d.C == 1)).sum() + .5; e = ((d.V == 0) & (d.C == 0)).sum() + .5
    lo = math.log(a * e / (b * c)); se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / e)
    return lo, se, lo - 1.96 * se, lo + 1.96 * se


def describe():
    d = pd.read_csv("data/final/capture_histories_default.csv")
    chans = [c for c in CH if d[c].sum() > 0]
    d["pattern"] = d[chans].astype(str).agg("".join, axis=1)
    pt = d.groupby(["pattern"]).size().rename("all").to_frame().join(
        d.pivot_table(index="pattern", columns="victim_type4", values="op_id", aggfunc="count", fill_value=0))
    pt.to_csv("output/capture_patterns.csv")
    rows = [("pooled",) + _logor(d)] + [(vt,) + _logor(g) for vt, g in d.groupby("victim_type4") if vt]
    h4 = pd.DataFrame(rows, columns=["group", "log_or", "se", "lo", "hi"])
    h4.to_csv("output/h4_vc_logor.csv", index=False)
    print(pt.to_string()); print(h4.round(3).to_string(index=False))


# =========================================================================== simulation study (calibrated generators)

def _patterns(J):
    return [p for p in itertools.product((0, 1), repeat=J) if any(p)]


def _fit_poisson(X, y, iters=100):
    beta = np.zeros(X.shape[1]); beta[0] = math.log(max(y.mean(), 0.5))
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30); mu = np.exp(eta)
        XtW = X.T * mu
        try:
            new = np.linalg.solve(XtW @ X, XtW @ (eta + (y - mu) / mu))
        except np.linalg.LinAlgError:
            return None
        done = np.max(np.abs(new - beta)) < 1e-9
        beta = new
        if done:
            break
    else:
        return None
    if np.max(np.abs(beta)) > 15:
        return None
    mu = np.exp(X @ beta)
    return beta, mu, float(np.sum(y * np.log(np.where(y > 0, mu, 1)) - mu))


def _best_loglinear(y, J):
    pairs_all = list(itertools.combinations(range(J), 2))
    best = None
    for r in range(len(pairs_all) + 1):
        for pairs in itertools.combinations(pairs_all, r):
            X = np.array([[1.0] + [float(p[j]) for j in range(J)] + [float(p[a] * p[b]) for a, b in pairs] for p in _patterns(J)])
            if X.shape[1] > len(y):
                continue
            f = _fit_poisson(X, y)
            if f is None:
                continue
            bic = -2 * f[2] + X.shape[1] * math.log(y.sum())
            if best is None or bic < best[0]:
                best = (bic, f[0], f[1])
    return None if best is None else {"mu": best[2], "mu0": math.exp(best[1][0])}


def _fit_latent_class(y, J, rng, K=2, iters=2000, starts=10):
    PAT = np.array(_patterns(J), float); n = y.sum(); best = None
    for _ in range(starts):
        pi = np.full(K, 1 / K); P = rng.uniform(0.05, 0.6, (K, J))
        for _ in range(iters):
            lik = np.exp(PAT @ np.log(P).T + (1 - PAT) @ np.log(1 - P).T)
            z0 = np.prod(1 - P, axis=1); p0 = float(pi @ z0)
            if p0 >= 0.995:
                break
            n0 = n * p0 / (1 - p0)
            r = lik * pi; r /= r.sum(1, keepdims=True)
            Nk = y @ r + n0 * (pi * z0 / p0)
            P_new = np.clip((PAT.T @ (y[:, None] * r)).T / Nk[:, None], 1e-4, 1 - 1e-4)
            pi_new = Nk / Nk.sum()
            done = np.max(np.abs(P_new - P)) < 1e-9
            P, pi = P_new, pi_new
            if done:
                break
        lik = np.exp(PAT @ np.log(P).T + (1 - PAT) @ np.log(1 - P).T)
        p0 = float(pi @ np.prod(1 - P, axis=1))
        if p0 >= 0.995:
            continue
        ll = float(y @ np.log(lik @ pi / (1 - p0)))
        if best is None or ll > best[0]:
            best = (ll, pi, P, n / (1 - p0))
    return None if best is None else {"pi": best[1], "P": best[2], "N": best[3]}


def _sim_latent_class(gen, N, J, rng):
    sizes = rng.multinomial(N, gen["pi"])
    idx = {p: i for i, p in enumerate(_patterns(J))}
    y = np.zeros(len(idx), int)
    for k, size in enumerate(sizes):
        H = (rng.random((size, J)) < gen["P"][k]).astype(int)
        for row in map(tuple, H[H.sum(1) > 0]):
            y[idx[row]] += 1
    return y


def simulate(infile="data/final/stratum_tables_default.csv", simfile="work/draws/sim_tables.csv", reps=50, seed=20261122):
    """50 tables per stratum from each of two generators fitted to the real table, then all four estimators in R."""
    rng = np.random.default_rng(seed)
    tabs = {}
    with open(infile, newline="") as f:
        for row in csv.DictReader(f):
            tabs.setdefault(row["stratum"], []).append(row)
    Path(simfile).parent.mkdir(parents=True, exist_ok=True)
    with open(simfile, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["stratum", "generator", "rep", "truth_N"] + CH + ["count"])
        for stratum, rows in tabs.items():
            chans = [c for c in CH if sum(int(r["count"]) for r in rows if r[c] == "1") > 0]
            J = len(chans)
            if J < 3:
                continue
            idx = {p: i for i, p in enumerate(_patterns(J))}
            y = np.zeros(len(idx))
            for r in rows:
                p = tuple(int(r[c]) for c in chans)
                if any(p):
                    y[idx[p]] += int(r["count"])
            ll = _best_loglinear(y, J)
            lc = _fit_latent_class(y, J, rng)
            gens = []
            if ll is not None:
                gens.append(("loglinear", ll["mu"].sum() + ll["mu0"], ll))
            if lc is not None:
                gens.append(("latentclass", lc["N"], lc))
            for name, truth, gen in gens:
                N_int = int(round(truth))
                for rep in range(reps):
                    if name == "loglinear":
                        ys = rng.poisson(gen["mu"]).astype(int)
                        truth_rep = int(ys.sum() + rng.poisson(gen["mu0"]))
                    else:
                        ys = _sim_latent_class(gen, N_int, J, rng)
                        truth_rep = N_int
                    for p, cnt in zip(_patterns(J), ys):
                        full = {c: "NA" for c in CH}
                        full.update({c: v for c, v in zip(chans, p)})
                        w.writerow([stratum, name, rep, truth_rep] + [full[c] for c in CH] + [int(cnt)])
    subprocess.run(R + ["simulate", simfile, "output/simulation_calibrated.csv"], check=True)
    f = "data/final/estimable_strata_d47.csv"
    _sim_warning(pd.read_csv(f).drop(columns="sim_warning", errors="ignore")).to_csv(f, index=False)


STAGES = {"estimate": estimate, "findings": findings, "h3": h3, "sensitivity": sensitivity, "describe": describe, "simulate": simulate}

if __name__ == "__main__":
    for n in sys.argv[1:] or list(STAGES):
        print(f"== {n}", flush=True)
        STAGES[n]()
