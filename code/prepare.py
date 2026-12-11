"""Step 1: raw data -> records, linkage, news coding, capture histories, stratum tables.

python3 code/prepare.py            run every stage in order
python3 code/prepare.py STAGE ...  run single stages (see STAGES at the bottom)
"""
import bisect, csv, html, itertools, json, os, random, re, subprocess, sys, threading, time, zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BIG4 = {"CHN", "IRN", "PRK", "RUS"}
CH = ["V", "G", "C", "M"]
OLD_N = {"certain": 203, "high": 395, "mid": 453, "low": 5229}


def key(a, b):
    return "|".join(sorted([a, b]))


def norm_key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def year_of(s):
    m = re.search(r"(19|20)\d\d", str(s))
    return int(m.group(0)) if m else None


# =========================================================================== CFR scrape

CFR_FIELDS = ["Date of report", "Affiliations", "Suspected victims", "Suspected state sponsor",
              "Type of incident", "Target category", "Victim government reaction"]


def _http(url, headers=None, tries=3, wait=5):
    import requests
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(wait * (attempt + 1))
    return None


def _cfr_parse(page, slug):
    main = page.split("Cyber Operations Home", 1)[-1].split("Footer", 1)[0]
    links = re.findall(r'<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', main.split("Read more", 1)[-1], flags=re.S)
    text = re.sub(r"<script.*?</script>|<style.*?</style>", "", main, flags=re.S)
    lines = [html.unescape(x).strip() for x in re.sub(r"<[^>]+>", "\n", text).split("\n")]
    lines = [x for x in lines if x]
    labels = set(CFR_FIELDS) | {"Read more"}
    rec = {"slug": slug, "name": lines[0] if lines else ""}
    for f in CFR_FIELDS:
        vals = []
        if f in lines:
            for x in lines[lines.index(f) + 1:]:
                if x in labels:
                    break
                vals.append(x)
        if f in ("Date of report", "Affiliations"):
            vals = vals[:1]
        rec[f] = ";".join(vals) if f in ("Suspected victims", "Target category") else " ".join(vals)
    targets = {"Government", "Private sector", "Civil society", "Military"}
    tc = [x for x in rec["Target category"].split(";") if x]
    extra = [x for x in tc if x not in targets]
    if extra:
        rec["Target category"] = ";".join(x for x in tc if x in targets)
        rec["Victim government reaction"] = ";".join(filter(None, [rec["Victim government reaction"]] + extra))
    start = None
    for f in ("Affiliations", "Date of report"):
        if f in lines:
            start = lines.index(f) + 2; break
    rec["description"] = ""
    if start is not None:
        desc = []
        for x in lines[start:]:
            if x in labels:
                break
            desc.append(x)
        rec["description"] = " ".join(desc)
    rec["source_urls"] = ";".join(u for u, _ in links)
    rec["source_titles"] = " | ".join(re.sub(r"<[^>]+>", "", html.unescape(t)).strip() for _, t in links)
    return rec


def cfr_scrape():
    base, raw = "https://www.cfr.org", Path("data/raw/cfr/html")
    raw.mkdir(parents=True, exist_ok=True)
    ua = {"User-Agent": "Mozilla/5.0 (academic research; who-gets-seen project)"}
    index = _http(f"{base}/cyber-operations/", ua)
    Path("data/raw/cfr/index.html").write_text(index, encoding="utf-8")
    slugs = sorted(set(re.findall(r'href="/cyber-operations/([a-z0-9-]+)/"', index)))
    rows = []
    for slug in slugs:
        f = raw / f"{slug}.html"
        if not f.exists():
            page = _http(f"{base}/cyber-operations/{slug}/", ua)
            if page is None:
                print("failed:", slug); continue
            f.write_text(page, encoding="utf-8"); time.sleep(1.0)
        rows.append(_cfr_parse(f.read_text(encoding="utf-8"), slug))
    cols = ["slug", "name", "description"] + CFR_FIELDS + ["source_urls", "source_titles"]
    with open("data/raw/cfr/cfr_tracker_scraped.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"CFR: {len(rows)} tracker pages")


# =========================================================================== CSIS: parse and code

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"

CSIS_STATES = {
    "china": "CHN", "chinese": "CHN", "prc": "CHN", "russia": "RUS", "russian": "RUS", "iran": "IRN",
    "iranian": "IRN", "north korea": "PRK", "north korean": "PRK", "dprk": "PRK", "united states": "USA",
    "u.s.": "USA", "american": "USA", "israel": "ISR", "israeli": "ISR", "united kingdom": "GBR",
    "british": "GBR", "uk": "GBR", "pakistan": "PAK", "pakistani": "PAK", "india": "IND", "indian": "IND",
    "vietnam": "VNM", "vietnamese": "VNM", "saudi arabia": "SAU", "saudi": "SAU", "united arab emirates": "ARE",
    "uae": "ARE", "emirati": "ARE", "turkey": "TUR", "turkish": "TUR", "syria": "SYR", "syrian": "SYR",
    "belarus": "BLR", "belarusian": "BLR", "egypt": "EGY", "egyptian": "EGY", "ethiopia": "ETH",
    "ethiopian": "ETH", "mexico": "MEX", "mexican": "MEX", "lebanon": "LBN", "lebanese": "LBN",
    "south korea": "KOR", "south korean": "KOR", "france": "FRA", "french": "FRA", "germany": "DEU",
    "german": "DEU", "ukraine": "UKR", "ukrainian": "UKR", "qatar": "QAT", "qatari": "QAT",
    "morocco": "MAR", "moroccan": "MAR", "bahrain": "BHR", "bahraini": "BHR", "kazakhstan": "KAZ",
}
STATE_LINK = [r"state[- ]sponsored", r"state[- ]backed", r"state[- ]linked", r"government[- ]backed",
              r"government[- ]sponsored", r"military intelligence", r"intelligence (service|agency|officers)",
              r"\bgru\b", r"\bfsb\b", r"\bsvr\b", r"\bmss\b", r"\bpla\b", r"\birgc\b", r"\bmois\b",
              r"reconnaissance general bureau", r"linked to the \w+ (government|military|state)",
              r"on behalf of the \w+ (government|state)", r"(attributed|attribute[sd]?) (the attack |it )?to"]
ACTOR_WORDS = (r"(hackers?|hacking group|group|actors?|operatives|intelligence|spies|apt|attempts?|attacks?|campaigns?|operations?|cyberattacks?|"
               r"(government|military)(?!\s+(employees|officials|networks|agencies|websites|systems|entities|targets|organizations|departments|personnel|contractors)))")
AGENCIES = {"cyber command": "USA", "cybercom": "USA", "nsa": "USA", "national security agency": "USA", "cia": "USA",
            "gchq": "GBR", "australian signals directorate": "AUS", "signals directorate": "AUS", "unit 8200": "ISR",
            "mossad": "ISR", "gru": "RUS", "fsb": "RUS", "svr": "RUS", "irgc": "IRN", "revolutionary guard": "IRN",
            "people's liberation army": "CHN", "pla": "CHN", "ministry of state security": "CHN", "mss": "CHN",
            "reconnaissance general bureau": "PRK"}
AGENT_VERB = r"(conducted|launched|carried out|targeted|hacked|attacked|breached|compromised|deployed|used|disrupted|infiltrated)"
CRIMINAL = [r"criminal", r"cybercriminal", r"cybercrime", r"ransomware gang", r"ransomware-as-a-service", r"hacktivist", r"anonymous", r"extortion"]


def _agency_actor(t):
    hits = []
    for name, iso in AGENCIES.items():
        for m in re.finditer(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", t):
            if re.search(AGENT_VERB, t[m.end(): m.end() + 60]):
                hits.append((m.start(), iso))
    return [iso for _, iso in sorted(hits)]


def csis_rule(text):
    t = " " + text.lower() + " "
    ag = _agency_actor(t)
    if ag:
        return 1, [ag[0]], "agency named as the actor"
    named = sorted({iso for name, iso in CSIS_STATES.items() if re.search(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", t)})
    link = next((p for p in STATE_LINK if re.search(p, t)), None)
    found = []
    for n in CSIS_STATES:
        for m in re.finditer(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])\W+(\w+\W+){0,2}" + ACTOR_WORDS, t):
            found.append((m.start(), CSIS_STATES[n]))
    adj_actor = [iso for _, iso in sorted(found)][:1]
    crim = next((p for p in CRIMINAL if re.search(p, t)), None)
    if crim and not link:
        return 0, [], f"criminal/hacktivist wording '{crim}', no state link"
    if link and named:
        return 1, (adj_actor if adj_actor else named), f"state-link wording '{link}' with named state"
    if adj_actor and not crim:
        return 1, adj_actor, "state named next to actor wording"
    if crim and not named:
        return 0, [], f"criminal/hacktivist wording '{crim}', no state"
    if not link and not adj_actor and not named:
        return 0, [], "no attribution wording"
    return "undecided", named, "mixed or weak signals"


def csis():
    subprocess.run(["pdftotext", "-layout", "data/raw/csis/csis_significant_cyber_incidents.pdf", "data/interim/csis.txt"], check=True)
    start = re.compile(rf"^\s*({MONTHS})\s+(\d{{4}})\s*[:.]\s*(.*)$")
    rng = re.compile(rf"^\s*({MONTHS})\s*[-–]\s*(?:{MONTHS})\s+(\d{{4}})\s*[:.]\s*(.*)$")
    year = re.compile(r"^\s*(\d{4})\s*[:.]\s*(.*)$")
    header = re.compile(r"\s*Center for Strategic and International Studies \(CSIS\) \| Washington, D\.C\.\s*")
    lines = open("data/interim/csis.txt", encoding="utf-8").read().replace("\f", "\n").split("\n")
    entries, cur, prev_blank = [], None, True
    for ln in lines:
        ln = header.sub(" ", ln).rstrip()
        if re.fullmatch(r"\s*\d{1,3}\s*", ln):
            continue
        m = start.match(ln) or rng.match(ln)
        y = year.match(ln) if prev_blank else None
        if m:
            if cur: entries.append(cur)
            mon = MONTHS.split("|").index(m.group(1)) + 1
            cur = {"entry_date": f"{m.group(2)}-{mon:02d}-01", "text": [m.group(3).strip()]}
        elif y:
            if cur: entries.append(cur)
            cur = {"entry_date": f"{y.group(1)}-01-01", "text": [y.group(2).strip()]}
        elif cur is not None and ln.strip():
            cur["text"].append(ln.strip())
        prev_blank = not ln.strip()
    if cur: entries.append(cur)
    c = pd.DataFrame({"item_id": [f"{i:04d}" for i in range(1, len(entries) + 1)],
                      "entry_date": [e["entry_date"] for e in entries],
                      "entry_text": [re.sub(r"\s+", " ", " ".join(e["text"])).strip() for e in entries]})
    c.to_csv("data/interim/csis_entries.csv", index=False, lineterminator="\r\n")
    manual = pd.read_csv("data/labels/csis_llm_codes.csv", dtype=str).fillna("").drop_duplicates("item_id", keep="last").set_index("item_id")
    res = [csis_rule(t) for t in c.entry_text]
    c["csis_rule"] = [str(x[0]) for x in res]; c["perp_states_rule"] = [";".join(x[1]) for x in res]; c["rule_reason"] = [x[2] for x in res]
    st, ps, by = [], [], []
    for r in c.itertuples():
        if r.csis_rule != "undecided":
            st.append(r.csis_rule); ps.append(r.perp_states_rule); by.append("rule")
        elif r.item_id in manual.index:
            st.append(manual.loc[r.item_id, "csis_state"]); ps.append(manual.loc[r.item_id, "perp_states"]); by.append("llm")
        else:
            st.append("undecided"); ps.append(r.perp_states_rule); by.append("none")
    c["csis_state"], c["perp_states"], c["coded_by"] = st, ps, by
    c.to_csv("data/interim/csis_coded.csv", index=False)
    yr = c.entry_date.str[:4].astype(int)
    print(f"CSIS: {len(c)} entries; 2010-2020 codes {c[(yr >= 2010) & (yr <= 2020)].csis_state.value_counts().to_dict()}")


# =========================================================================== scope rule

SCOPE_COLS = ["record_id", "frame", "frame_record_id", "name", "description", "start_raw", "start_raw_precision",
              "end_raw", "perp_raw", "actor_raw", "victim_countries_raw", "victim_type_raw", "incident_type_raw",
              "intensity_raw", "source_urls", "eur_source_disclosure", "eur_attribution_basis", "eur_attributing_actor"]
COW = {"2": "USA", "365": "RUS", "369": "UKR", "372": "GEO", "630": "IRN", "640": "TUR", "652": "SYR",
       "666": "ISR", "710": "CHN", "713": "TWN", "731": "PRK", "732": "KOR", "740": "JPN", "750": "IND",
       "770": "PAK", "816": "VNM"}
DCID_NAMES = {"US": "USA", "UK": "GBR", "N Korea": "PRK", "S Korea": "KOR", "Russia": "RUS", "China": "CHN",
              "Iran": "IRN", "Israel": "ISR", "India": "IND", "Pakistan": "PAK", "Japan": "JPN", "Taiwan": "TWN",
              "Ukraine": "UKR", "Georgia": "GEO", "Turkey": "TUR", "Syria": "SYR", "Vietnam": "VNM",
              "Saudi Arabia": "SAU", "Afghanistan": "AFG", "Australia": "AUS", "Bahrain": "BHR", "Canada": "CAN",
              "Estonia": "EST", "France": "FRA", "Germany": "DEU", "Iraq": "IRQ", "Lebanon": "LBN",
              "Lithuania": "LTU", "Philippines": "PHL", "Poland": "POL", "Singapore": "SGP"}
in_years = lambda x: (year_of(x) or 0) in range(2010, 2021)


def _scope_eurepoc(flow):
    d = pd.read_csv("data/raw/eurepoc/eurepoc_global_dataset_1_3.csv", low_memory=False, dtype=str).fillna("")
    n0 = len(d)
    cat = d["initiator_category"].str.split(";")
    a = d[cat.apply(lambda xs: any(x.strip() in ("State", "State affiliated actor") for x in xs))]
    named = a["initiator_country"].str.split(";").apply(lambda xs: any(x.strip() not in ("", "Unknown", "Not attributed") for x in xs))
    n_unnamed = int((~named).sum()); a = a[named]
    n1 = len(a)

    def start(r):
        if r["start_date"] and r["start_date"] != "Not available":
            return r["start_date"], ("year" if r["start_date"].startswith("01.01.") else "day")
        att = [x for x in r["attribution_date"].split(";") if year_of(x)]
        return (att[0], "year") if att else ("", "")
    s = a.apply(start, axis=1, result_type="expand"); a = a.assign(start_raw=s[0], start_raw_precision=s[1])
    a = a[a["start_raw"].apply(in_years)]
    flow.append({"frame": "EUR", "raw_rows": n0, "unnamed_state_removed": n_unnamed, "after_rule_a_state_attributed": n1, "after_rule_b_2010_2020": len(a)})
    return pd.DataFrame({
        "record_id": "EUR_" + a["incident_id"], "frame": "EUR", "frame_record_id": a["incident_id"],
        "name": a["name"], "description": a["description"], "start_raw": a["start_raw"],
        "start_raw_precision": a["start_raw_precision"], "end_raw": a["end_date"].replace("Not available", ""),
        "perp_raw": a["initiator_country"], "actor_raw": a["initiator_name"],
        "victim_countries_raw": a["receiver_country"], "victim_type_raw": a["receiver_category"],
        "incident_type_raw": a["incident_type"], "intensity_raw": a["weighted_intensity"],
        "source_urls": a["source_url"], "eur_source_disclosure": a["source_disclosure"],
        "eur_attribution_basis": a["attribution_basis"], "eur_attributing_actor": a["attributing_actor"]})


def _scope_cfr(flow):
    d = pd.read_csv("data/raw/cfr/cfr_tracker_scraped.csv", dtype=str).fillna("")
    n0 = len(d)
    d = d[~d["description"].str.match(r"^\s*(This|The) (threat )?(actor|group)\b", case=False)]
    n_prof = n0 - len(d)
    spon = d["Suspected state sponsor"].str.strip()
    a = d[(spon != "") & (~spon.str.lower().isin(["unknown", "none", "n/a"]))]
    n1 = len(a)
    a = a[a["Date of report"].apply(in_years)]
    flow.append({"frame": "CFR", "raw_rows": n0, "actor_profile_pages_removed": n_prof,
                 "after_rule_a_state_attributed": n1, "after_rule_b_2010_2020": len(a)})
    return pd.DataFrame({
        "record_id": "CFR_" + a["slug"], "frame": "CFR", "frame_record_id": a["slug"], "name": a["name"],
        "description": a["description"], "start_raw": a["Date of report"], "start_raw_precision": "year",
        "end_raw": "", "perp_raw": a["Suspected state sponsor"], "actor_raw": a["Affiliations"],
        "victim_countries_raw": a["Suspected victims"], "victim_type_raw": a["Target category"],
        "incident_type_raw": a["Type of incident"], "intensity_raw": "", "source_urls": a["source_urls"],
        "eur_source_disclosure": "", "eur_attribution_basis": "", "eur_attributing_actor": ""})


def _scope_dcid(flow):
    d = pd.read_csv("data/raw/dcid/Master_DCID_2.0_Release_public_Sep2022.tab", sep="\t", dtype=str).fillna("")
    for c in ("StateA", "StateB", "Name"):
        d[c] = d[c].str.strip().str.strip('"').str.strip()
    n0 = len(d)
    d["perp"] = d["initiator"].map(COW).fillna("")
    a = d[d["perp"] != ""]; n1 = len(a)
    start = pd.to_datetime(a["interactionstartdate"], errors="coerce")
    a = a[(start.dt.year >= 2010) & (start.dt.year <= 2020)]
    A, B = a["StateA"].map(DCID_NAMES), a["StateB"].map(DCID_NAMES)
    victim = A.where(B == a["perp"], B)
    src = a[[f"Sources{i}" for i in range(1, 6)]].apply(lambda r: ";".join(x.strip() for x in r if x.strip().startswith("http")), axis=1)
    flow.append({"frame": "DCID", "raw_rows": n0, "after_rule_a_state_attributed": n1, "after_rule_b_2010_2020": len(a)})
    return pd.DataFrame({
        "record_id": "DCID_" + a["Cyberincidentnum"], "frame": "DCID", "frame_record_id": a["Cyberincidentnum"],
        "name": a["Name"], "description": a["Sources1"].where(~a["Sources1"].str.startswith("http"), ""),
        "start_raw": a["interactionstartdate"], "start_raw_precision": "day", "end_raw": a["interactionenddate"],
        "perp_raw": a["perp"], "actor_raw": "", "victim_countries_raw": victim, "victim_type_raw": "dcid_targettype_" + a["targettype"],
        "incident_type_raw": "dcid_method_" + a["method"], "intensity_raw": a["severity"], "source_urls": src,
        "eur_source_disclosure": "", "eur_attribution_basis": "", "eur_attributing_actor": ""})


def _scope_csis(flow):
    d = pd.read_csv("data/interim/csis_coded.csv", dtype=str).fillna("")
    n0 = len(d)
    n_unnamed = int((d["csis_state"] == "U").sum())
    a = d[d["csis_state"] == "1"]; n1 = len(a)
    a = a[a["entry_date"].apply(in_years)]
    flow.append({"frame": "CSIS", "raw_rows": n0, "unnamed_state_removed": n_unnamed, "after_rule_a_state_attributed": n1, "after_rule_b_2010_2020": len(a)})
    return pd.DataFrame({
        "record_id": "CSIS_" + a["item_id"], "frame": "CSIS", "frame_record_id": a["item_id"], "name": "",
        "description": a["entry_text"], "start_raw": a["entry_date"], "start_raw_precision": "month",
        "end_raw": "", "perp_raw": a["perp_states"], "actor_raw": "", "victim_countries_raw": "",
        "victim_type_raw": "", "incident_type_raw": "", "intensity_raw": "", "source_urls": "",
        "eur_source_disclosure": "", "eur_attribution_basis": "", "eur_attributing_actor": ""})


def scope():
    flow = []
    rec = pd.concat([_scope_eurepoc(flow), _scope_cfr(flow), _scope_dcid(flow), _scope_csis(flow)], ignore_index=True)[SCOPE_COLS]
    assert rec["record_id"].is_unique
    rec.to_csv("data/interim/records_scoped.csv", index=False)
    Path("output").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flow).to_csv("output/flow_table.csv", index=False)
    print(pd.DataFrame(flow).to_string(index=False)); print(f"{len(rec)} scoped records")


# =========================================================================== actor aliases, civil-society frame

def _iso3(x):
    import pycountry
    if not x: return ""
    x = x.strip()
    try:
        c = pycountry.countries.get(alpha_2=x) if len(x) == 2 else pycountry.countries.lookup(x)
        return c.alpha_3 if c else ""
    except LookupError:
        return {"Russia": "RUS", "Russian Federation": "RUS", "North Korea": "PRK", "Korea (North)": "PRK",
                "Iran": "IRN", "South Korea": "KOR", "Vietnam": "VNM", "Syria": "SYR", "Taiwan": "TWN"}.get(x, "")


def aliases():
    mitre = json.load(open("data/raw/actors/enterprise-attack.json"))
    groups = [o for o in mitre["objects"] if o["type"] == "intrusion-set" and not o.get("revoked") and not o.get("x_mitre_deprecated")]
    misp = json.load(open("data/raw/actors/misp-threat-actor.json"))["values"]
    canon_of, state_of, src_of = {}, {}, {}
    for g in groups:
        for a in [g["name"]] + g.get("aliases", []):
            canon_of.setdefault(norm_key(a), g["name"]); src_of.setdefault(norm_key(a), "MITRE")
    for v in misp:
        meta = v.get("meta", {})
        keys = [norm_key(n) for n in [v["value"]] + meta.get("synonyms", []) if norm_key(n)]
        canon = next((canon_of[k] for k in keys if k in canon_of), v["value"])
        state = _iso3(meta.get("country", "")) or _iso3((meta.get("cfr-suspected-state-sponsor") or "").split(",")[0])
        for k in keys:
            canon_of.setdefault(k, canon); src_of.setdefault(k, "MISP")
        if state:
            state_of.setdefault(canon, state)
    rows = [{"alias": k, "canonical": c, "state": state_of.get(c, ""), "source": src_of[k]} for k, c in sorted(canon_of.items())]
    pd.DataFrame(rows).to_csv("data/labels/actor_alias_table.csv", index=False, lineterminator="\r\n")
    print(f"{len(rows)} aliases, {len(set(canon_of.values()))} canonical actors")


def civ_frame():
    ops = pd.read_csv("data/labels/civ_llm_ops.csv", dtype=str).fillna("")
    lst = pd.read_csv("data/labels/civ_reports_list.csv", dtype=str).fillna("")
    ops = ops[ops.attribution_strength.isin(["stated", "suspected"]) & ops.start_date.str[:4].astype(int).between(2010, 2020)]
    url = dict(zip(lst.item_id, lst.report_url))
    out = pd.DataFrame({
        "record_id": "CIV_" + ops.item_id + "_" + ops.op_index, "frame": "CIV", "frame_record_id": ops.item_id + "_" + ops.op_index,
        "name": ops.name, "description": ops.description, "start_raw": ops.start_date, "start_raw_precision": ops.start_precision,
        "end_raw": "", "perp_raw": ops.perp_state, "actor_raw": ops.actor, "victim_countries_raw": ops.victim_countries,
        "victim_type_raw": ops.victim_type5, "incident_type_raw": "", "intensity_raw": "", "source_urls": ops.item_id.map(url),
        "eur_source_disclosure": "", "eur_attribution_basis": "", "eur_attributing_actor": "",
        "victim_type5": ops.victim_type5, "civ_overt": ops.overt, "civ_domestic": ops.domestic})
    out.to_csv("data/labels/civ_frame.csv", index=False)
    print(f"{len(out)} civil-society records")


# =========================================================================== normalize -> records.csv

FIX = {"russia": "RUS", "russian federation": "RUS", "iran": "IRN", "iran, islamic republic of": "IRN",
       "iran (islamic republic of)": "IRN", "north korea": "PRK", "korea, democratic people's republic of": "PRK",
       "korea (democratic people's republic of)": "PRK", "dprk": "PRK", "south korea": "KOR", "korea, republic of": "KOR",
       "korea (republic of)": "KOR", "republic of korea": "KOR", "us": "USA", "u.s.": "USA", "united states": "USA",
       "united states of america": "USA", "uk": "GBR", "united kingdom": "GBR", "britain": "GBR", "great britain": "GBR",
       "vietnam": "VNM", "viet nam": "VNM", "syria": "SYR", "taiwan": "TWN", "taiwan, province of china": "TWN",
       "kosovo": "XKX", "palestine": "PSE", "palestine, state of": "PSE", "turkey": "TUR", "türkiye": "TUR",
       "czech republic": "CZE", "czechia": "CZE", "bolivia": "BOL", "venezuela": "VEN", "tanzania": "TZA",
       "moldova": "MDA", "laos": "LAO", "hong kong": "HKG", "macau": "MAC", "brunei": "BRN", "uae": "ARE",
       "the netherlands": "NLD", "holland": "NLD", "ivory coast": "CIV"}
ADJ = {"chinese": "CHN", "russian": "RUS", "iranian": "IRN", "north korean": "PRK", "south korean": "KOR",
       "american": "USA", "israeli": "ISR", "british": "GBR", "pakistani": "PAK", "indian": "IND",
       "vietnamese": "VNM", "saudi": "SAU", "emirati": "ARE", "turkish": "TUR", "syrian": "SYR", "ukrainian": "UKR",
       "german": "DEU", "french": "FRA", "japanese": "JPN", "taiwanese": "TWN", "australian": "AUS",
       "canadian": "CAN", "polish": "POL", "georgian": "GEO", "estonian": "EST", "lebanese": "LBN",
       "egyptian": "EGY", "ethiopian": "ETH", "mexican": "MEX", "qatari": "QAT", "bahraini": "BHR",
       "kazakh": "KAZ", "belarusian": "BLR", "italian": "ITA", "spanish": "ESP", "dutch": "NLD",
       "norwegian": "NOR", "swedish": "SWE", "danish": "DNK", "finnish": "FIN", "czech": "CZE",
       "indonesian": "IDN", "malaysian": "MYS", "philippine": "PHL", "thai": "THA", "singaporean": "SGP",
       "uyghur": "CHN", "tibetan": "CHN", "kurdish": "", "palestinian": "PSE"}
IO_NAMES = {"eu (institutions)": "BEL", "nato (institutions)": "BEL", "eu (region)": "", "nato (region)": "",
            "united nations": "USA", "un": "USA"}
MON = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
VICTIM_KEYS = {
    "CIV": r"journalist|activist|dissident|human rights|ngo|civil society|protester|protestor|diaspora|uyghur|"
           r"tibetan|opposition|lawyer|exile|minorit|religious",
    "CI": r"power|grid|electric|energy|oil|gas |pipeline|water|nuclear|telecom|bank|financial|hospital|health|"
          r"airport|airline|port |shipping|utility|utilities|satellite|election infrastructure|swift|stock exchange",
    "GOV": r"government|ministry|military|parliament|embass|diplomat|defen[cs]e|election|officials|agency|navy|"
           r"army|air force|police|cabinet|senate|congress|white house|pentagon",
    "PRIV": r"compan|firm|corporat|business|industr|universit|think tank|media|news|contractor|manufactur|retail"}


def normalize():
    import pycountry
    R_ = pd.read_csv("data/interim/records_scoped.csv", dtype=str).fillna("")
    R_ = pd.concat([R_, pd.read_csv("data/labels/civ_frame.csv", dtype=str)], ignore_index=True).fillna("")

    name2iso = dict(FIX)
    for c in pycountry.countries:
        for n in (c.name, getattr(c, "common_name", None), getattr(c, "official_name", None)):
            if n:
                name2iso.setdefault(n.lower(), c.alpha_3)
    text_names = sorted([k for k in name2iso if len(k) >= 4] + ["u.s.", "uk", "uae", "dprk"], key=len, reverse=True)

    def to_iso_list(raw):
        out, parts = [], []
        for p in raw.split(";"):
            k = p.strip().lower()
            if k in name2iso or k in IO_NAMES or re.fullmatch(r"[a-z]{3}", k):
                parts.append(p)
            else:
                parts.extend(p.split(","))
        for part in parts:
            k = part.strip().lower()
            if k in IO_NAMES:
                if IO_NAMES[k] and IO_NAMES[k] not in out:
                    out.append(IO_NAMES[k])
                continue
            if not k or k in ("unknown", "not available", "not attributed", "global", "worldwide", "multiple"):
                continue
            iso = name2iso.get(k) or (k.upper() if re.fullmatch(r"[a-z]{3}", k) else "")
            if iso and iso not in out:
                out.append(iso)
        return out

    def countries_in_text(text):
        t = " " + text.lower() + " "; hits = []
        for name in text_names:
            for m in re.finditer(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", t):
                hits.append((m.start(), name2iso[name] if name in name2iso else FIX.get(name, "")))
        for a, iso in ADJ.items():
            if iso:
                for m in re.finditer(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", t):
                    hits.append((m.start(), iso))
        out = []
        for _, iso in sorted(hits):
            if iso and iso not in out:
                out.append(iso)
        return out

    def parse_date(raw, frame, given_precision):
        raw = (raw or "").split(";")[0].strip()
        if not raw:
            return "", ""
        try:
            if frame == "EUR" and re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", raw):
                d, m, y = map(int, raw.split("."))
                if given_precision == "year":
                    return f"{y}-01-01", "year"
                return date(y, m, d).isoformat(), given_precision or "day"
            if frame == "CFR":
                m = re.fullmatch(r"([A-Za-z]{3})[a-z]*\.? (\d{4})", raw)
                if m:
                    return f"{m.group(2)}-{MON[m.group(1).lower()]:02d}-01", "year"
            if frame == "DCID":
                mo, dy, y = map(int, raw.split("/")); return date(y, mo, dy).isoformat(), "day"
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
                return raw, given_precision or "day"
        except (ValueError, KeyError):
            pass
        y = re.search(r"(19|20)\d\d", raw)
        return (f"{y.group(0)}-01-01", "year") if y else ("", "")

    alias = pd.concat([pd.read_csv("data/labels/actor_alias_hand.csv", dtype=str),
                       pd.read_csv("data/labels/actor_alias_table.csv", dtype=str)]).fillna("").drop_duplicates("alias")
    ALIAS = dict(zip(alias.alias, alias.canonical))
    ASTATE = {}
    for c_, st_ in zip(alias.canonical, alias.state):
        if st_ and c_ not in ASTATE:
            ASTATE[c_] = st_
    mitre = json.load(open("data/raw/actors/enterprise-attack.json"))
    display = set()
    for o in mitre["objects"]:
        if o["type"] == "intrusion-set" and not o.get("revoked"):
            display.update([o["name"]] + o.get("aliases", []))
    for v in json.load(open("data/raw/actors/misp-threat-actor.json"))["values"]:
        display.update([v["value"]] + v.get("meta", {}).get("synonyms", []))
    stop = {"Equation", "Turbine", "Inception", "Charger", "Cleaver", "Sands Casino", "Karma", "Bitter", "BITTER",
            "Hacking Team", "HackingTeam", "Candiru", "NSO Group", "FinFisher", "Pegasus"}
    display = sorted({d for d in display if (len(d) >= 5 or re.search(r"\d", d)) and d not in stop and norm_key(d) in ALIAS},
                     key=len, reverse=True)
    display_re = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(d) for d in display) + r")(?![A-Za-z0-9])")

    def resolve_actor(actor_raw, text):
        for part in re.split(r";|,| and |/|<|\(|\)| fka ", actor_raw):
            k = norm_key(part)
            if k and k in ALIAS:
                return ALIAS[k], "field"
        m = display_re.search(text)
        return (ALIAS[norm_key(m.group(1))], "text") if m else ("", "")

    xw = pd.read_csv("data/labels/victim_crosswalk.csv", dtype=str).fillna("")
    XW = {(r.frame, r.victim_type_raw): r.victim_type5 for r in xw.itertuples()}

    def victim_types(r):
        if r.frame == "CIV":
            return [r.victim_type5] if r.victim_type5 else []
        if r.frame in ("EUR", "CFR", "DCID"):
            out = []
            for v in r.victim_type_raw.split(";"):
                t = XW.get((r.frame, v.strip()), "")
                if t and t not in out:
                    out.append(t)
            return out
        t = r.description.lower(); hits = []
        for typ, pat in VICTIM_KEYS.items():
            m = re.search(pat, t)
            if m:
                hits.append((m.start(), typ))
        return [typ for _, typ in sorted(hits)]

    oh = pd.read_excel("data/raw/worldbank/OGHIST.xlsx", "Country Analytical History", header=None)
    fy_col = {str(v): i for i, v in enumerate(oh.iloc[4].tolist()) if str(v).startswith("FY")}
    INCOME = {}
    for _, row in oh.iloc[6:].iterrows():
        iso = str(row[0]).strip()
        if re.fullmatch(r"[A-Z]{3}", iso):
            INCOME[iso] = {fy: str(row[i]).strip() for fy, i in fy_col.items()}

    def income(iso, year):
        if not iso or iso not in INCOME or not year:
            return "", ""
        target = int(year) + 1
        for off in (0, -1, 1, -2, 2, -3, 3):
            fy = f"FY{(target + off) % 100:02d}"
            v = INCOME[iso].get(fy, "..")
            if v not in ("..", "", "nan"):
                return ("H" if v == "H" else "NH"), ("" if off == 0 else f"nearest year {fy}")
        return "", "unclassified"

    eur_raw = pd.read_csv("data/raw/eurepoc/eurepoc_global_dataset_1_3.csv", dtype=str, low_memory=False).fillna("")
    extra = {r.incident_id: {"has_disruption": r.has_disruption, "incident_type": r.incident_type} for r in eur_raw.itertuples()}
    dc = pd.read_csv("data/raw/dcid/Master_DCID_2.0_Release_public_Sep2022.tab", sep="\t", dtype=str).fillna("")
    for r in dc.itertuples():
        extra["DCID_" + r.Cyberincidentnum] = {"cyber_objective": r.cyber_objective.strip()}

    def overt(r):
        t = (r.incident_type_raw + " " + r.description).lower()
        if r.frame == "EUR":
            e = extra.get(r.frame_record_id, {})
            return int("true" in e.get("has_disruption", "").lower() or "doxing" in e.get("incident_type", "").lower()
                       or "disruption" in r.incident_type_raw.lower())
        if r.frame == "CFR":
            return int(bool(re.search(r"sabotage|destruction|denial of service|defacement|doxing", r.incident_type_raw.lower())))
        if r.frame == "CIV":
            return int(r.civ_overt or 0)
        if r.frame == "DCID":
            e = extra.get("DCID_" + r.frame_record_id, {})
            return int(r.incident_type_raw in ("dcid_method_1", "dcid_method_2") or e.get("cyber_objective") in ("1", "4"))
        return int(bool(re.search(r"disrupt|ddos|denial[- ]of[- ]service|defac|wiper|destroy|destruct|ransomware|leak|"
                                  r"outage|offline|shut down|sabotage|erase", t)))

    rows = []
    for r in R_.itertuples():
        perps = to_iso_list(r.perp_raw) if r.frame != "CSIS" else [p for p in r.perp_raw.split(";") if p]
        perp = perps[0] if perps else ""
        sd, sp = parse_date(r.start_raw, r.frame, r.start_raw_precision)
        ed, ep = parse_date(r.end_raw, r.frame, "") if r.end_raw else ("", "")
        actor_c, actor_how = resolve_actor(r.actor_raw, f"{r.name} {r.description}")
        contested = int(len(perps) > 1 or bool(actor_c and ASTATE.get(actor_c) and ASTATE.get(actor_c) != perp))
        if r.frame in ("EUR", "DCID", "CIV"):
            vic = to_iso_list(r.victim_countries_raw)
        elif r.frame == "CFR":
            vic = to_iso_list(r.victim_countries_raw) or [c for c in countries_in_text(r.victim_countries_raw + " " + r.description) if c not in perps]
        else:
            vic = [c for c in countries_in_text(r.description) if c not in perps]
        vt = victim_types(r)
        vt5 = vt[0] if vt else ""
        vt4 = "GOV" if vt5 == "IO" else vt5
        pvc = vic[0] if vic else ("BEL" if vt5 == "IO" else "")
        yr = sd[:4]
        inc, inc_note = income(pvc, yr)
        rows.append({
            "record_id": r.record_id, "frame": r.frame, "frame_record_id": r.frame_record_id, "name": r.name,
            "description": r.description, "start_date": sd, "start_precision": sp, "end_date": ed, "end_precision": ep,
            "start_year": yr, "perp_state": perp, "perp_states_all": ";".join(perps), "actor_raw": r.actor_raw,
            "actor_canonical": actor_c or (f"UNKNOWN_{perp}" if perp else "UNKNOWN"), "actor_found_in": actor_how,
            "attribution_contested": contested, "victim_countries": ";".join(vic), "primary_victim_country": pvc,
            "victim_type_raw": r.victim_type_raw, "victim_types_all": ";".join(vt), "victim_type5": vt5, "victim_type4": vt4,
            "income_group": inc, "income_note": inc_note, "perp_bloc": "BIG4" if perp in BIG4 else ("OTHER" if perp else ""),
            "domestic": int(bool(perp) and perp == pvc), "overt": overt(r), "intensity": r.intensity_raw,
            "source_urls": r.source_urls, "eur_source_disclosure": r.eur_source_disclosure,
            "eur_attribution_basis": r.eur_attribution_basis, "eur_attributing_actor": r.eur_attributing_actor})
    out = pd.DataFrame(rows)
    ok = (out.victim_type4 != "") & (out.income_group != "") & (out.perp_bloc != "")
    out["stratum"] = (out.victim_type4 + "_" + out.income_group + "_" + out.perp_bloc).where(ok, "")
    out.to_csv("data/interim/records.csv", index=False)
    print(f"{len(out)} records; by frame {out.frame.value_counts().to_dict()}")


# =========================================================================== linkage input, Splink baseline

LINK_SEED = 20261122
INP = Path("data/interim/link_input.parquet")


def norm_url(u):
    u = u.strip().lower()
    u = re.sub(r"^https?://", "", u); u = re.sub(r"^www\.", "", u)
    u = re.sub(r"[?&]utm_[^&]*", "", u); u = u.split("#")[0].rstrip("/")
    return u


def _days(d):
    try:
        y, m, dd = map(int, d.split("-")); return (date(y, m, dd) - date(1970, 1, 1)).days
    except Exception:
        return None


def link_input():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    r = pd.read_csv("data/interim/records.csv", dtype=str).fillna("")
    r["victim_countries"] = r.victim_countries.apply(lambda s: [x for x in s.split(";") if x])
    r["source_urls"] = r.source_urls.apply(lambda s: sorted({norm_url(x) for x in s.split(";") if x.strip()}))
    r["start_day"] = r.start_date.apply(_days)
    r["end_day"] = [_days(e) if e else s for e, s in zip(r.end_date, r.start_day)]
    r["start_year"] = r.start_year.astype(int)
    for c in ("actor_canonical", "perp_state", "primary_victim_country"):
        r[c] = r[c].replace("", None)
    r.loc[r.actor_canonical.str.startswith("UNKNOWN", na=False), "actor_canonical"] = None
    tf = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True).fit_transform((r.name + " " + r.description).tolist())
    k = min(100, tf.shape[1] - 1)
    vec = TruncatedSVD(n_components=k, random_state=LINK_SEED).fit_transform(tf)
    vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    r["text_vec"] = [list(map(float, v)) for v in vec]
    r["source_dataset"] = r.frame
    cols = ["record_id", "source_dataset", "frame", "name", "description", "start_year", "start_day", "end_day",
            "perp_state", "primary_victim_country", "actor_canonical", "victim_countries", "source_urls", "text_vec"]
    r[cols].to_parquet(INP, index=False)
    print(f"{len(r)} records -> {INP}")

def within_frame_rules():
    d = pd.read_parquet(INP)
    edges = []
    dc = d[d.frame == "DCID"].copy()
    dc["stem"] = dc.name.str.replace(r"[_ ]?[A-Z]$", "", regex=True).str.strip().str.lower()
    for _, g in dc.groupby(["stem", "start_day"]):
        ids = list(g.record_id)
        edges += [(ids[0], i) for i in ids[1:]]
    for _, g in d[d.frame == "CIV"].groupby(["actor_canonical", "perp_state", "start_day"], dropna=False):
        ids = list(g.record_id)
        if len(ids) > 1 and g.actor_canonical.notna().all():
            edges += [(ids[0], i) for i in ids[1:]]
    return edges


# =========================================================================== source channels, Common Crawl text

G_RE = re.compile(r"(\.gov(\.[a-z]{2})?$|\.mil$|(^|\.)gc\.ca$|(^|\.)gov\.uk$|europa\.eu$|\.gouv\.fr$|\.bund\.de$|(^|\.)bsi\.de$|"
                  r"(^|\.)admin\.ch$|ncsc\.|(^|\.)cert\.|cert\.[a-z]{2}$|cisa\.gov|us-cert|nato\.int$|(^|\.)gov\.[a-z]{2}$|"
                  r"\.govt\.nz$|mod\.uk$|parliament\.uk$|government\.nl$|rijksoverheid\.nl$|police\.uk$|fbi\.gov|ic3\.gov|"
                  r"president\.|kremlin\.ru$|mid\.ru$|mfa\.|un\.org$|ohchr\.org$|congress\.gov$|senate\.gov$|house\.gov$)")
DOMAIN_LISTS = {
    "V": "fireeye.com mandiant.com crowdstrike.com kaspersky.com securelist.com symantec.com broadcom.com "
         "symantec-enterprise-blogs.security.com welivesecurity.com eset.com trendmicro.com blog.trendmicro.com "
         "unit42.paloaltonetworks.com paloaltonetworks.com researchcenter.paloaltonetworks.com research.checkpoint.com "
         "checkpoint.com blog.talosintelligence.com talosintelligence.com cisco.com recordedfuture.com proofpoint.com "
         "secureworks.com clearskysec.com threatconnect.com mcafee.com malwarebytes.com blog.malwarebytes.com sophos.com "
         "news.sophos.com nakedsecurity.sophos.com f-secure.com labs.f-secure.com bitdefender.com dragos.com lookout.com "
         "blog.lookout.com fortinet.com fortiguard.com anomali.com cybereason.com sentinelone.com volexity.com intezer.com "
         "group-ib.com ptsecurity.com 360.cn 360.net antiy.net qianxin.com ahnlab.com asec.ahnlab.com estsecurity.com "
         "avast.com decoded.avast.io carbonblack.com zscaler.com accenture.com pwc.co.uk baesystems.com "
         "baesystemsai.blogspot.com flashpoint-intel.com flashpoint.io deepinstinct.com cylance.com blogs.blackberry.com "
         "blackberry.com morphisec.com digitalshadows.com socradar.io kaspersky.co.uk ics-cert.kaspersky.com "
         "trellix.com "
         "netscout.com arbornetworks.com asert.arbornetworks.com threatgeek.com fidelissecurity.com "
         "blog.360totalsecurity.com securityintelligence.com ibm.com xforce.ibm.com nccgroup.com research.nccgroup.com "
         "secureworks.jp lab52.io s2grupo.es telsy.com yoroi.company team-cymru.com cofense.com phishlabs.com "
         "riskiq.com domaintools.com dragonthreatlabs.blogspot.com nshc.net threatbook.cn rising.com.cn "
         "tencent.com dbappsecurity.com.cn kaspersky.ru drweb.com bi.zone ptsecurity.ru cert-ee.ru "
         "vxunderground.org",
    "C": "citizenlab.ca amnesty.org securitylab.amnesty.org accessnow.org eff.org privacyinternational.org "
         "frontlinedefenders.org r3d.mx socialtic.org article19.org cpj.org rsf.org hrw.org "
         "digitalrightsfoundation.pk smex.org cyberpeaceinstitute.org",
    "P": "microsoft.com blogs.microsoft.com news.microsoft.com blog.google security.googleblog.com googleblog.com "
         "googleprojectzero.blogspot.com about.fb.com transparency.fb.com newsroom.fb.com fb.com blog.twitter.com "
         "cloud.google.com storage.googleapis.com",
    "M": "reuters.com nytimes.com cyberscoop.com bleepingcomputer.com wired.com wired.co.uk therecord.media "
         "darkreading.com zdnet.com thehackernews.com securityaffairs.com securityaffairs.co washingtonpost.com "
         "theguardian.com bbc.com bbc.co.uk arstechnica.com securityweek.com wsj.com hackread.com forbes.com heise.de "
         "govinfosecurity.com apnews.com threatpost.com spiegel.de abc.net.au theregister.co.uk theregister.com "
         "bloomberg.com jpost.com timesofisrael.com computerworld.com cbc.ca rferl.org bankinfosecurity.com "
         "theverge.com techcrunch.com cnn.com edition.cnn.com infosecurity-magazine.com netzpolitik.org nbcnews.com "
         "scmagazine.com scmagazineuk.com dw.com ft.com krebsonsecurity.com thediplomat.com news.softpedia.com "
         "vice.com motherboard.vice.com politico.com politico.eu axios.com nknews.org yonhapnews.co.kr "
         "koreaherald.com koreatimes.co.kr scmp.com haaretz.com ynetnews.com israelhayom.com aljazeera.com "
         "france24.com lemonde.fr lefigaro.fr zeit.de sueddeutsche.de faz.net tagesschau.de nzz.ch derstandard.at "
         "kyivpost.com ukrinform.net unian.info euronews.com independent.co.uk telegraph.co.uk thetimes.co.uk "
         "dailymail.co.uk mirror.co.uk news.sky.com skynews.com cbsnews.com abcnews.go.com nbcnews.com foxnews.com "
         "usatoday.com latimes.com npr.org pbs.org theatlantic.com newyorker.com time.com economist.com "
         "businessinsider.com cnbc.com marketwatch.com fortune.com fastcompany.com yahoo.com news.yahoo.com "
         "huffpost.com huffingtonpost.com thedailybeast.com slate.com vox.com theintercept.com propublica.org "
         "buzzfeednews.com buzzfeed.com mashable.com engadget.com gizmodo.com cnet.com pcworld.com pcmag.com "
         "csoonline.com networkworld.com informationweek.com eweek.com techradar.com tomsguide.com "
         "theregister.co.uk v3.co.uk computerweekly.com itpro.co.uk itnews.com.au zdnet.co.uk "
         "cybersecuritydive.com securitymagazine.com helpnetsecurity.com hackernews.com thenextweb.com "
         "japantimes.co.jp asahi.com mainichi.jp nikkei.com asia.nikkei.com straitstimes.com channelnewsasia.com "
         "hindustantimes.com timesofindia.indiatimes.com indianexpress.com thehindu.com ndtv.com dawn.com "
         "tribune.com.pk geo.tv arabnews.com thenationalnews.com gulfnews.com middleeasteye.net al-monitor.com "
         "tass.com rt.com themoscowtimes.com meduza.io interfax.com novayagazeta.ru kommersant.ru "
         "globalnews.ca thestar.com theglobeandmail.com smh.com.au theage.com.au news.com.au "
         "stuff.co.nz nzherald.co.nz bellingcat.com forbiddenstories.org occrp.org icij.org lawfareblog.com "
         "lawfaremedia.org justsecurity.org darknetdiaries.com",
    "X": "twitter.com x.com t.co wikipedia.org en.wikipedia.org cfr.org csis.org eurepoc.eu github.com pastebin.com "
         "youtube.com youtu.be facebook.com instagram.com linkedin.com reddit.com schneier.com scribd.com "
         "documentcloud.org dropbox.com drive.google.com docs.google.com virustotal.com archive.org archive.is "
         "archive.ph medium.com t.me telegram.org",
}


def domains():
    s = pd.read_csv("data/interim/source_urls.csv", dtype=str).fillna("")

    def unwrap(u):
        m = re.match(r"web\.archive\.org/web/\d+[a-z_]*/(?:https?://)?(?:www\.)?(.*)", u)
        return m.group(1) if m else u
    s["url_unwrapped"] = s.url_norm.apply(unwrap)
    s["domain"] = s.url_unwrapped.str.split("/").str[0].str.replace(r"^www\.", "", regex=True)
    look = {}
    for code, words in DOMAIN_LISTS.items():
        for w in words.split():
            look.setdefault(w.rstrip("/"), code)
    hand = dict(pd.read_csv("data/labels/domain_channel_hand.csv", dtype=str).fillna("")[["domain", "channel"]].values)

    def code(dom):
        if dom in hand:
            return hand[dom], "hand"
        if dom in look:
            return look[dom], "list"
        parts = dom.split(".")
        for i in range(1, len(parts) - 1):
            p = ".".join(parts[i:])
            if p in hand:
                return hand[p], "hand"
            if p in look:
                return look[p], "list"
        if G_RE.search(dom):
            return "G", "rule"
        if re.search(r"[=&%{}$ ]", dom) or "." not in dom:
            return "X", "fragment"
        m = re.match(r"(.+)\.translate\.goog$", dom)
        if m:
            orig = re.sub(r"^www\.", "", m.group(1).replace("--", "@").replace("-", ".").replace("@", "-"))
            return code(orig)[0] or "M", "translated"
        return "M", "default_news"
    dt = s.groupby("domain").size().rename("urls").reset_index()
    dt[["channel", "how"]] = dt.domain.apply(lambda d: pd.Series(code(d)))
    dt.sort_values("urls", ascending=False).to_csv("data/labels/domain_channel_table.csv", index=False)
    s = s.drop(columns=[c for c in s.columns if c.startswith("channel")]).merge(dt[["domain", "channel"]], on="domain", how="left")
    s.to_csv("data/interim/source_urls.csv", index=False)
    print(f"{len(dt)} domains; URLs by channel {s.channel.value_counts().to_dict()}")


CC_DATA = "https://data.commoncrawl.org/"
CC_HEAD = {"User-Agent": "research-crawl-reader/1.0 (academic project; low rate)"}
CC_CACHE = os.environ.get("CC_CACHE", "cc_cache")
CC_PASS1 = ["CC-MAIN-2018-05", "CC-MAIN-2020-05", "CC-MAIN-2016-07", "CC-MAIN-2022-05", "CC-MAIN-2019-04",
            "CC-MAIN-2017-04", "CC-MAIN-2021-04", "CC-MAIN-2015-06", "CC-MAIN-2014-10", "CC-MAIN-2023-06"]
CC_PASS2 = ["CC-MAIN-2015-06", "CC-MAIN-2014-10", "CC-MAIN-2016-44", "CC-MAIN-2017-39", "CC-MAIN-2018-34", "CC-MAIN-2019-30",
            "CC-MAIN-2020-34", "CC-MAIN-2021-31", "CC-MAIN-2022-40", "CC-MAIN-2023-40", "CC-MAIN-2024-33", "CC-MAIN-2025-33"]


def _cc_get(url, headers=None, tries=6):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers={**CC_HEAD, **(headers or {})}, timeout=60)
            if r.status_code in (200, 206):
                return r
        except requests.RequestException:
            pass
        time.sleep(min(30, 2 ** k))
    return None


def _cc_record(hit, with_date):
    import gzip, io, trafilatura
    _, h = hit
    off, ln = int(h["offset"]), int(h["length"])
    r = _cc_get(CC_DATA + h["filename"], {"Range": f"bytes={off}-{off + ln - 1}"}, tries=5)
    if r is None:
        return None, None
    raw = gzip.GzipFile(fileobj=io.BytesIO(r.content)).read()
    parts = raw.split(b"\r\n\r\n", 2)
    page = (parts[2] if len(parts) == 3 else raw).decode("utf-8", errors="replace")
    text = trafilatura.extract(page, include_comments=False, include_tables=False) or ""
    meta = trafilatura.extract_metadata(page)
    title = (meta.title or "") if meta else ""
    return text, title + ("␟" + (meta.date or "") if meta and with_date else "")


def _cc_lookup(crawl, want, workers=6):
    """Binary-search each SURT key in the crawl's cluster.idx, range-fetch that CDX block, keep 200 HTML captures."""
    if not os.path.exists(f"{CC_CACHE}/{crawl}.idx"):
        os.makedirs(CC_CACHE, exist_ok=True)
        r = _cc_get(f"{CC_DATA}cc-index/collections/{crawl}/indexes/cluster.idx")
        open(f"{CC_CACHE}/{crawl}.idx", "wb").write(r.content)
    keys, blocks = [], []
    with open(f"{CC_CACHE}/{crawl}.idx") as f:
        for line in f:
            k, fn, off, ln, _ = line.rstrip("\n").split("\t")
            keys.append(k.split(" ")[0]); blocks.append((fn, int(off), int(ln)))
    by_block = defaultdict(list)
    for s in want:
        i = bisect.bisect_left(keys, s) - 1
        for j in {max(i, 0), max(i + 1, 0)}:
            if j < len(blocks):
                by_block[blocks[j]].append(s)
    found, lock = {}, threading.Lock()

    def scan(item):
        (fn, off, ln), ss = item
        r = _cc_get(f"{CC_DATA}cc-index/collections/{crawl}/indexes/{fn}", {"Range": f"bytes={off}-{off + ln - 1}"})
        if r is None:
            return
        sset = set(ss)
        for line in zlib.decompress(r.content, 16 + zlib.MAX_WBITS).decode("utf-8", "replace").splitlines():
            k, _, rest = line.partition(" ")
            if k in sset:
                js = json.loads(rest.partition(" ")[2])
                if js.get("status", "200") == "200" and "html" in js.get("mime", "html") and k not in found:
                    with lock:
                        found.setdefault(k, js)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(scan, by_block.items()))
    return found


def _cc_pass(crawls, with_date, outfile="data/raw/cc/texts.jsonl", workers=6):
    import surt as surtlib
    rows = pd.read_csv("data/interim/source_urls.csv", dtype=str).fillna("")
    rows = rows[rows.channel != "X"]
    done = set()
    if os.path.exists(outfile):
        done = {json.loads(l)["source_id"] for l in open(outfile) if l.strip() and json.loads(l)["status"] == "hit"}
    rows = rows[~rows.source_id.isin(done)]
    want = defaultdict(list)
    for r in rows.to_dict("records"):
        u = r["url_unwrapped"] or r["url_norm"]
        try:
            s = surtlib.surt(u if u.startswith("http") else "http://" + u)
        except Exception:
            s = None
        if s:
            want[s].append(r)
    hits = {}
    for c in crawls:
        todo = {s: v for s, v in want.items() if s not in hits}
        if not todo:
            break
        for s, js in _cc_lookup(c, todo, workers).items():
            hits[s] = (c, js)
        print(f"{c}: {len(hits)}/{len(want)} found", flush=True)

    def fetch(item):
        s, rws = item
        hit = hits.get(s)
        text, title = _cc_record(hit, with_date) if hit else (None, None)
        return [{"source_id": r["source_id"], "url": r["url_unwrapped"] or r["url_norm"],
                 "status": "hit" if hit and text is not None else ("miss" if not hit else "error"),
                 "crawl": hit[0] if hit else None, "timestamp": hit[1].get("timestamp") if hit else None,
                 "title": title or "", "text": (text or "")[:20000]} for r in rws]
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    with open(outfile, "a") as fo, ThreadPoolExecutor(workers) as ex:
        for recs in ex.map(fetch, want.items()):
            for rec in recs:
                if rec["status"] != "error":
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")


def common_crawl():
    _cc_pass(CC_PASS1, with_date=False)
    _cc_pass(CC_PASS2, with_date=True)


def enrich():
    d = pd.read_parquet(INP)
    s = pd.read_csv("data/interim/source_urls.csv", dtype=str)
    u2id = dict(zip(s.url_norm, s.source_id))
    txt = {}
    for line in open("data/raw/cc/texts.jsonl"):
        r = json.loads(line)
        if r["status"] == "hit" and len(r["text"]) > 300:
            txt[r["source_id"]] = (r.get("title") or "") + " " + r["text"][:3000]
    rows = []
    for r in d.itertuples():
        got = [txt[u2id[u]] for u in r.source_urls if u in u2id and u2id[u] in txt][:5]
        rows.append((r.record_id, len(got), len(r.source_urls), " ".join([r.name, r.description] + got)))
    out = pd.DataFrame(rows, columns=["record_id", "n_fetched", "n_sources", "etext"])
    out.to_parquet("data/interim/record_texts.parquet", index=False)
    print(f"{len(txt)} usable texts; records with a fetched source: {(out.n_fetched > 0).mean():.1%}")


# =========================================================================== supervised pair scorer and clustering

SCORE_SEED = 20261130
FEAT = Path("data/interim/pair_features.parquet")
SCORED = Path("data/interim/pair_scores.parquet")
UNIV = Path("data/interim/pair_universe.csv")
TOK_STOP = set("the of and in a to by on vs vs. hack hacks attack attacks against targeting compromise operation group "
               "campaign cyber with for from part".split())
X_COLS = ["same_frame", "actor_known", "actor_same", "perp_same", "url_shared", "dom_jac", "vic_jac", "name_jac",
          "desc_jac", "cos", "date_gap_yr", "date_overlap", "profile_any", "profile_x_actor", "frame_x_name", "frame_x_actor"]
X_TEXT = ["etext_cos", "etext_both", "etext_cos_both"]


def scored():
    s = pd.read_parquet(SCORED); u = set(pd.read_csv(UNIV).pair_id)
    return s[s.pair_id.isin(u) | ((s.p >= 0.5) & (os.environ.get("ALLPAIRS") == "1"))]


def _toks(s):
    s = re.sub(r"[_\-/]", " ", s.lower())
    return {t for t in re.findall(r"[a-z0-9]+", s) if t not in TOK_STOP and len(t) > 1}


def candidates():
    from sklearn.feature_extraction.text import TfidfVectorizer
    d = pd.read_parquet(INP).reset_index(drop=True)
    yr = d.start_year.to_numpy()
    pairs = set()

    def block(col, gap):
        for _, g in d[d[col].notna()].groupby(col):
            idx = g.index.to_numpy()
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    a, b = idx[i], idx[j]
                    if abs(yr[a] - yr[b]) <= gap:
                        pairs.add((a, b) if a < b else (b, a))
    block("perp_state", 1); block("primary_victim_country", 1); block("actor_canonical", 3)
    pos = {r: i for i, r in enumerate(d.record_id)}
    g = pd.read_csv("data/interim/pairs_gold_compare.csv", dtype=str)
    for p in list(g.pair_id) + list(pd.read_csv(UNIV).pair_id):
        a, b = p.split("|")
        if a in pos and b in pos:
            i, j = sorted([pos[a], pos[b]]); pairs.add((i, j))
    I = np.array([p[0] for p in pairs]); J = np.array([p[1] for p in pairs])
    vec = np.vstack(d.text_vec.to_numpy())
    names = [_toks(x) for x in d.name]; desc = [_toks(x) for x in d.description]
    urls = [set(x) for x in d.source_urls]
    doms = [{re.sub(r"^www\.", "", u.split("/")[0]) for u in x} for x in d.source_urls]
    vic = [set(x) for x in d.victim_countries]
    sd = d.start_day.to_numpy(float); ed = d.end_day.to_numpy(float)
    rec = pd.read_csv("data/interim/records.csv", dtype=str).fillna("").set_index("record_id")
    profile = np.array([1 if (f == "CFR" and rec.loc[r, "actor_raw"] and _toks(rec.loc[r, "name"]) and
                              _toks(rec.loc[r, "name"]) <= _toks(rec.loc[r, "actor_raw"] + " " + rec.loc[r, "actor_canonical"])) else 0
                        for r, f in zip(d.record_id, d.frame)])
    jac = lambda A, B: len(A & B) / len(A | B) if (A or B) else 0.0
    f = pd.DataFrame({"a": d.record_id.to_numpy()[I], "b": d.record_id.to_numpy()[J]})
    f["pair_id"] = [key(a, b) for a, b in zip(f.a, f.b)]
    f["same_frame"] = (d.frame.to_numpy()[I] == d.frame.to_numpy()[J]).astype(int)
    act_a, act_b = d.actor_canonical.to_numpy()[I], d.actor_canonical.to_numpy()[J]
    known = np.array([x is not None and y is not None for x, y in zip(act_a, act_b)])
    f["actor_known"] = known.astype(int)
    f["actor_same"] = np.array([k and x == y for k, x, y in zip(known, act_a, act_b)]).astype(int)
    pa, pb = d.perp_state.to_numpy()[I], d.perp_state.to_numpy()[J]
    f["perp_same"] = np.array([x is not None and x == y for x, y in zip(pa, pb)]).astype(int)
    f["url_shared"] = [min(len(urls[i] & urls[j]), 3) for i, j in zip(I, J)]
    f["dom_jac"] = [jac(doms[i], doms[j]) for i, j in zip(I, J)]
    f["vic_jac"] = [jac(vic[i], vic[j]) for i, j in zip(I, J)]
    f["name_jac"] = [jac(names[i], names[j]) for i, j in zip(I, J)]
    f["desc_jac"] = [jac(desc[i], desc[j]) for i, j in zip(I, J)]
    f["cos"] = np.sum(vec[I] * vec[J], axis=1)
    ok = ~np.isnan(sd[I]) & ~np.isnan(sd[J])
    gap = np.where(ok, np.maximum(0, np.maximum(sd[I] - ed[J], sd[J] - ed[I])), 400) / 365.25
    f["date_gap_yr"] = np.minimum(gap, 3)
    f["date_overlap"] = (ok & (gap * 365.25 <= 31)).astype(int)
    f["profile_any"] = np.maximum(profile[I], profile[J])
    f["profile_x_actor"] = f.profile_any * f.actor_same
    f["frame_x_name"] = f.same_frame * f.name_jac
    f["frame_x_actor"] = f.same_frame * f.actor_same
    f["frames"] = [",".join(sorted([x, y])) for x, y in zip(d.frame.to_numpy()[I], d.frame.to_numpy()[J])]
    et = pd.read_parquet("data/interim/record_texts.parquet").set_index("record_id").reindex(d.record_id)
    X = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.5, sublinear_tf=True).fit_transform(et.etext.fillna(""))
    both = ((et.n_fetched.to_numpy()[I] > 0) & (et.n_fetched.to_numpy()[J] > 0)).astype(int)
    cs = np.asarray(X[I].multiply(X[J]).sum(axis=1)).ravel()
    f["etext_cos"] = cs; f["etext_both"] = both; f["etext_cos_both"] = cs * both
    f.to_parquet(FEAT, index=False)
    print(f"{len(f)} candidate pairs ({f.same_frame.sum()} within-frame)")


def labelled(f):
    h = pd.read_csv("data/interim/pairs_gold_compare.csv", dtype=str)
    h = h[h.gold_match.isin(["0", "1"])][["pair_id", "gold_match", "band"]].copy()
    h["pair_id"] = [key(*p.split("|")) for p in h.pair_id]; h["y"] = h.gold_match.astype(int); h["src"] = "human"
    c = pd.read_csv("data/interim/llm_new_pairs.csv", dtype=str)
    c = c[c.llm_broad.isin(["0", "1"])].copy()
    c["pair_id"] = [key(*p.split("|")) for p in c.pair_id]; c["y"] = c.llm_broad.astype(int); c["src"] = "llm"
    c = c[~c.pair_id.isin(h.pair_id)]
    lab = pd.concat([h[["pair_id", "y", "src", "band"]], c[["pair_id", "y", "src"]]])
    return lab.merge(f, on="pair_id", how="inner")


def model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))


def wmetrics(y, w, p, t):
    pos = p >= t
    tp = np.sum(w * y * pos); fp = np.sum(w * (1 - y) * pos); fn = np.sum(w * y * ~pos)
    pr = tp / (tp + fp) if tp + fp else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else np.nan)


def _fit(text=True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    sfx = "" if text else "_notext"
    f = pd.read_parquet(FEAT)
    cols = X_COLS + (X_TEXT if text else [])
    lab = labelled(f)
    H = lab[lab.src == "human"].reset_index(drop=True); C = lab[lab.src == "llm"]
    rng = np.random.default_rng(SCORE_SEED)
    oof = np.zeros(len(H)); oof_h = np.zeros(len(H))
    for rep in range(20):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SCORE_SEED + rep).split(H, H.y):
            m = model().fit(pd.concat([H.iloc[tr], C])[cols], pd.concat([H.iloc[tr], C]).y)
            oof[te] += m.predict_proba(H.iloc[te][cols])[:, 1] / 20
            m2 = model().fit(H.iloc[tr][cols], H.iloc[tr].y)
            oof_h[te] += m2.predict_proba(H.iloc[te][cols])[:, 1] / 20
    nb = H.band.value_counts().to_dict(); w = np.array([OLD_N[b] / nb[b] for b in H.band])
    rows = []
    for name, p in [("human+llm", oof), ("human_only", oof_h)]:
        for t in np.round(np.arange(0.2, 0.91, 0.05), 2):
            pr, rc, f1 = wmetrics(H.y.to_numpy(float), w, p, t)
            bs = []
            for _ in range(1000):
                idx = np.concatenate([rng.choice(np.where(H.band == b)[0], (H.band == b).sum()) for b in nb])
                bs.append(wmetrics(H.y.to_numpy(float)[idx], w[idx], p[idx], t))
            lo, hi = np.nanpercentile(np.array(bs, float), [2.5, 97.5], axis=0)
            rows.append(dict(train=name, tau=t, precision=pr, recall=rc, f1=f1, f1_lo=lo[2], f1_hi=hi[2],
                             p_lo=lo[0], p_hi=hi[0], r_lo=lo[1], r_hi=hi[1]))
    ev = pd.DataFrame(rows)
    Path("output").mkdir(parents=True, exist_ok=True)
    ev.to_csv(f"output/pair_scorer_cv{sfx}.csv", index=False)
    best = ev[ev.train == "human+llm"].sort_values("f1", ascending=False).iloc[0]
    t = best.tau
    split = {}
    for sf in (0, 1):
        s = (H.same_frame == sf).to_numpy()
        split["within" if sf else "cross"] = dict(zip(["precision", "recall", "f1"], wmetrics(H.y.to_numpy(float)[s], w[s], oof[s], t)))
    m = model().fit(lab[cols], lab.y)
    f["p_raw"] = m.predict_proba(f[cols])[:, 1]
    lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
    pl = LogisticRegression(C=1e6).fit(lg(oof).reshape(-1, 1), H.y, sample_weight=w)
    f["p"] = pl.predict_proba(lg(f.p_raw.to_numpy()).reshape(-1, 1))[:, 1]
    out = {"best_tau": float(t), "best": best.to_dict(), "within_cross_at_best": split,
           "coefficients_std": dict(zip(cols, np.round(m[-1].coef_[0], 3))), "n_candidates": len(f),
           "n_p_ge_best": int((f.p >= t).sum()), "platt": {"a": float(pl.coef_[0][0]), "b": float(pl.intercept_[0])},
           "expected_matches_raw": float(f.p_raw.sum()), "expected_matches_cal": float(f.p.sum())}
    if text:
        f.to_parquet(SCORED, index=False)
    H.assign(oof=oof).to_csv(f"data/interim/pair_scorer_oof{sfx}.csv", index=False)
    Path(f"output/pair_scorer{sfx}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"scorer{sfx}: best tau {t}, F1 {best.f1:.3f}; Platt a {out['platt']['a']:.3f} b {out['platt']['b']:.3f}")


def fit():
    _fit(text=True)
    _fit(text=False)


def components(edges, ids, weights=None, tau=0.5):
    """Average-linkage clustering inside each connected component; missing pairs count as score 0."""
    import networkx as nx
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    edges = list(edges); weights = [1.0] * len(edges) if weights is None else list(weights)
    g = nx.Graph(); g.add_nodes_from(ids)
    for (a, b), w in zip(edges, weights):
        g.add_edge(a, b, w=w)
    groups = []
    for comp in nx.connected_components(g):
        comp = sorted(comp)
        if len(comp) <= 2:
            groups.append(comp); continue
        pos = {r: i for i, r in enumerate(comp)}; D = np.ones((len(comp), len(comp)))
        for a, b, w in g.subgraph(comp).edges(data="w"):
            D[pos[a], pos[b]] = D[pos[b], pos[a]] = 1 - w
        np.fill_diagonal(D, 0)
        lab = fcluster(linkage(squareform(D, checks=False), "average"), t=1 - tau + 1e-9, criterion="distance")
        for k in np.unique(lab):
            groups.append([comp[i] for i in np.where(lab == k)[0]])
    groups.sort(key=lambda c: sorted(c)[0])
    return [(rid, f"OP{i:05d}") for i, grp in enumerate(groups) for rid in grp]


def cluster():
    ids = pd.read_parquet(INP).record_id
    s = scored(); e = s[s.p >= 0.02]
    Path("data/final").mkdir(parents=True, exist_ok=True)
    for tau in (0.3, 0.5, 0.8):
        out = pd.DataFrame(components(zip(e.a, e.b), ids, e.p, tau), columns=["record_id", "op_id"])
        out.to_csv(f"data/final/clusters_s{tau}.csv", index=False)
        print(f"tau={tau}: {out.op_id.nunique()} operations")


def impute_linkage(M=20):
    ids = pd.read_parquet(INP).record_id
    s = scored(); s = s[s.p >= 0.02]
    out = []
    for m in range(1, M + 1):
        rng = np.random.default_rng(SCORE_SEED + m)
        k = s[rng.random(len(s)) < s.p]
        out.append(pd.DataFrame(components(zip(k.a, k.b), ids, None, 0.5), columns=["record_id", "op_id"]).assign(version=m))
    pd.concat(out)[["version", "record_id", "op_id"]].to_csv("data/final/linkage_imputations.csv", index=False)
    print(f"{M} linkage imputations")


# =========================================================================== news originality

URLDATE = re.compile(r"/(20[012]\d)[/-](0[1-9]|1[0-2])(?:[/-](0[1-9]|[12]\d|3[01]))?/")
DERIVATIVE_PHRASES = [
    r"according to (a|the|new) (report|analysis|research|blog post|advisory)",
    r"(report|analysis|research) (by|from|published by)",
    r"researchers (at|from|with) ",
    r"said in a (report|statement|blog post|advisory)",
    r"(the|an) (indictment|advisory|press release|statement) (said|says|alleged|alleges|released)",
    r"first reported by",
]
ORIGINAL_PHRASES = [
    r"(obtained|reviewed|seen) by (the |)(new york times|washington post|reuters|wired|bloomberg|associated press|ap|guardian|financial times|wall street journal|this outlet|us|the times|the post)",
    r"documents (obtained|reviewed|seen) by",
    r"according to (documents|records|emails|files) (obtained|reviewed)",
    r"in an interview with (the |)(new york times|washington post|reuters|wired|bloomberg|associated press|guardian|financial times|wall street journal)",
    r"(an|our|a months-long) investigation (by|found|revealed)",
    r"(our|an independent) (technical |forensic )?analysis",
    r"told (the |)(new york times|washington post|reuters|wired|bloomberg|associated press|guardian|financial times|wall street journal) (exclusively|in an interview)",
]
OWN = {
    "learned": r"\b(has|have|had) learned\b|\blearned that\b",
    "obtained": r"\b(obtained|reviewed|seen|viewed) by\b|\bobtained (a copy|documents)\b",
    "told_outlet": r"\btold (the |)(new york times|washington post|reuters|wired|bloomberg|ap|associated press|guardian|bbc|abc|cbc|"
                   r"cyberscoop|zdnet|ars|motherboard|wsj|wall street journal|financial times|forbes|nbc|cnn|the record|"
                   r"the daily beast|vice|politico|axios|yonhap|spiegel|le monde)\b",
    "officials": r"according to (u\.s\. |senior |several |two |three |western |government |intelligence |current and former )?"
                 r"(officials|sources|people familiar|people with knowledge|a person familiar|a source)",
    "sources_said": r"\b(sources|officials) (said|say|told)\b|\bspeaking on (the )?condition of anonymity\b|\brequested anonymity\b",
    "investigation": r"\b(an|our|a joint|a months-long) investigation (by|found|revealed|established)\b|\binvestigation has established\b",
    "exclusive": r"\bexclusive(ly)?\b",
    "documents": r"\b(secret|classified|internal|leaked) (document|documents|memo|report|assessment)\b|\baffidavit\b",
}
DER = {
    "acc_report": r"according to (a|the|new|its) (report|analysis|research|blog|advisory|alert|statement)",
    "said_in_report": r"said in a (report|statement|blog post|advisory|post)|wrote in a (report|blog post)",
    "researchers": r"\bresearchers (at|from|with|said|say|found|discovered)\b",
    "published_by": r"(report|analysis|research) (published|released) by|published (a|its) report",
    "announcement": r"\b(indictment|advisory|press release|press conference|joint alert|announced)\b",
    "firm_said": r"\b(security|cybersecurity) (firm|company|researchers?) [A-Z]?\w* ?(said|says|found)",
}


def _org(domain):
    parts = domain.replace("www.", "").split(".")
    return parts[-3] if len(parts) >= 3 and parts[-2] in ("co", "com", "gov", "org", "ac") else (parts[-2] if len(parts) >= 2 else domain)


def _presort(row):
    tp = row.get("text_file") or ""
    text = Path(tp).read_text(encoding="utf-8", errors="replace") if tp and Path(tp).exists() else ""
    if len(text) < 500:
        return "undecided", "no usable text"
    low = text.lower()
    earlier = [(o.strip(), d.strip()) for o, _, d in (p.partition("|") for p in filter(None, (row.get("earlier_sources") or "").split(";")))]
    pub = row.get("pub_date") or ""
    earlier_before = [(o, d) for o, d in earlier if d and pub and d < pub]
    names_hit = [o for o, _ in earlier_before if o and o.lower() in low]
    deriv_hit = [p for p in DERIVATIVE_PHRASES if re.search(p, low)]
    orig_hit = [p for p in ORIGINAL_PHRASES if re.search(p, low)]
    if earlier_before and (names_hit or deriv_hit) and not orig_hit:
        return "derivative", f"after earlier source; cites {names_hit[:2] or deriv_hit[:1]}"
    if orig_hit and not earlier_before and not deriv_hit:
        return "original", f"no earlier source; original wording {orig_hit[:1]}"
    return "undecided", "mixed or no decisive signal"


def media():
    su = pd.read_csv("data/interim/source_urls.csv", dtype=str).fillna("")
    sm = su.set_index("source_id")
    li = pd.read_parquet(INP)[["record_id", "source_urls"]]
    cl = pd.read_csv("data/final/clusters_s0.5.csv", dtype=str).set_index("record_id").op_id
    u2id = dict(zip(su.url_norm, su.source_id)); sid2url = dict(zip(su.source_id, su.url_norm))
    texts = {}
    for line in open("data/raw/cc/texts.jsonl"):
        r = json.loads(line)
        if r["status"] == "hit" and len(r["text"]) >= 300:
            title, _, mdate = (r.get("title") or "").partition("␟")
            texts[r["source_id"]] = (title, mdate[:10], r["text"])
    tdir = Path("data/interim/texts_media"); tdir.mkdir(parents=True, exist_ok=True)
    op_src = {}
    for rid, us in zip(li.record_id, li.source_urls):
        if rid in cl.index:
            op_src.setdefault(cl[rid], set()).update(u2id[u] for u in us if u in u2id)

    def date_of(s):
        m = URLDATE.search("/" + sid2url.get(s, "") + "/")
        return f"{m.group(1)}-{m.group(2)}-{m.group(3) or '01'}" if m else (texts[s][1] if s in texts else "")
    rows = []
    for op, ss in op_src.items():
        ss = sorted(ss)
        earlier = ";".join(f"{_org(sm.domain[s])}|{date_of(s)}" for s in ss if sm.channel.get(s, "X") in ("V", "P", "G", "C"))
        for s in ss:
            if sm.channel.get(s, "X") != "M":
                continue
            tf = ""
            if s in texts:
                tf = str(tdir / f"{s}.txt"); Path(tf).write_text(texts[s][0] + "\n" + texts[s][2], encoding="utf-8")
            rows.append(dict(item_id=s, source_id=s, op_id=op, url=sid2url.get(s, ""), domain=sm.domain[s],
                             pub_date=date_of(s), text_file=tf, earlier_sources=earlier))
    m = pd.DataFrame(rows).drop_duplicates("source_id")
    order = pd.read_csv("data/labels/media_row_order.csv", dtype=str).source_id
    m = m.set_index("source_id").loc[order].reset_index()[["item_id", "source_id", "op_id", "url", "domain", "pub_date", "text_file", "earlier_sources"]]
    m.to_csv("data/interim/media_sources.csv", index=False)
    lab = [_presort(r) for r in m.fillna("").to_dict("records")]
    m["rule_label"] = [x[0] for x in lab]; m["rule_reason"] = [x[1] for x in lab]
    m.to_csv("data/interim/media_presorted.csv", index=False)
    print(f"{len(m)} news sources; rule labels {m.rule_label.value_counts().to_dict()}")


def _cue_feats(text, rule):
    low = text.lower(); words = max(len(low.split()), 1)
    f = {k: min(len(re.findall(p, low)), 5) / words * 1000 for k, p in {**OWN, **DER}.items()}
    f["own_any"] = int(any(re.search(p, low) for p in OWN.values()))
    f["der_any"] = int(any(re.search(p, low) for p in DER.values()))
    f["len_log"] = np.log1p(words)
    f["rule_der"] = int(rule == "derivative"); f["rule_orig"] = int(rule == "original")
    return f


def media_cues():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    p = pd.read_csv("data/interim/media_presorted.csv", dtype=str)
    g = pd.read_csv("data/labels/media_gold.csv", dtype=str)
    m = p[p.text_file.notna()][["item_id", "text_file", "rule_label"]].copy()
    m["label"] = m.item_id.map(dict(zip(g.source_id, g.original_gold)))
    m[["item_id", "text_file", "label", "rule_label"]].to_csv("data/interim/media_items.csv", index=False)
    m = m.fillna("")
    X = pd.DataFrame([_cue_feats(Path(t).read_text(encoding="utf-8", errors="replace"), r) for t, r in zip(m.text_file, m.rule_label)])
    lab = m.label.isin(["0", "1"]).to_numpy(); y = m.label[lab].astype(int).to_numpy()
    XL = X[lab].to_numpy(); oof = np.zeros(lab.sum())
    for rep in range(20):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(XL, y):
            mdl = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(XL[tr], y[tr])
            oof[te] += mdl.predict_proba(XL[te])[:, 1] / 20
    best = max(np.arange(0.2, 0.81, 0.05), key=lambda t: cohen_kappa_score(y, (oof >= t).astype(int)))
    pr = (oof >= best).astype(int)
    mdl = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(XL, y)
    p = mdl.predict_proba(X.to_numpy())[:, 1]
    out = pd.DataFrame({"item_id": m.item_id, "pred_prob": p, "pred_label": (p >= best).astype(int), "label": m.label,
                        "prediction_type": np.where(lab, "out_of_fold", "full_model")})
    out.loc[lab, "pred_prob"] = oof; out.loc[lab, "pred_label"] = pr
    out.to_csv("data/interim/media_pred_cues.csv", index=False)
    print(f"sourcing cues: AUC {roc_auc_score(y, oof):.3f}, threshold {best:.2f}, kappa {cohen_kappa_score(y, pr):.3f}")


def source_labels():
    su = pd.read_csv("data/interim/source_urls.csv", dtype=str).fillna("")
    cue = pd.read_csv("data/interim/media_pred_cues.csv", dtype=str).set_index("item_id")
    pre = pd.read_csv("data/interim/media_presorted.csv", dtype=str).fillna("").set_index("source_id")

    def label(sid, ch):
        if ch in ("V", "P", "G", "C"):
            return "1"
        if ch != "M":
            return "0"
        if sid in pre.index and pre.rule_label[sid] == "derivative":
            return "0"
        return cue.pred_label[sid] if sid in cue.index else "0"
    sm = su[["source_id", "url_raw", "domain", "channel"]].copy()
    sm["channel_group"] = sm.channel.map(lambda c: c if c in ("M", "X") else "other")
    sm["original_machine"] = [label(s, c) for s, c in zip(sm.source_id, sm.channel)]
    sm["note"] = sm.channel.map(lambda c: "media revived (Common Crawl text); cues model / rules; no text -> 0" if c == "M" else "")
    sm.to_csv("data/interim/source_machine.csv", index=False)
    imp = sm[["source_id", "channel", "original_machine"]].copy()
    imp["channel"] = [("M" if s in cue.index else "Mnotext") if c == "M" else c for s, c in zip(imp.source_id, imp.channel)]
    imp.to_csv("data/interim/source_machine_imp.csv", index=False)
    print(sm.groupby("channel").original_machine.value_counts().unstack(fill_value=0))


def impute_coding(M=20):
    """M versions of each source's original flag: gold label where coded, else a draw at the gold-estimated rate."""
    rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    src = rd("data/interim/source_machine_imp.csv")
    gold = {r["source_id"]: int(r["original_gold"]) for r in rd("data/labels/gold_sources_final.csv")
            if r.get("original_gold", "").strip() in ("0", "1")}
    group = lambda ch: "M" if ch == "M" else "other"
    cells = defaultdict(lambda: [0, 0])
    for r in src:
        if r["source_id"] in gold:
            c = cells[(group(r["channel"]), int(r["original_machine"]))]
            c[0] += gold[r["source_id"]]; c[1] += 1
    rng = random.Random(20261122)
    summary, versions = [], []
    for m in range(1, M + 1):
        p = {k: rng.betavariate(1 + v[0], 1 + v[1] - v[0]) for k, v in cells.items()}
        out, n_orig = [], 0
        for r in src:
            if r["source_id"] in gold:
                val = gold[r["source_id"]]
            else:
                prob = p.get((group(r["channel"]), int(r["original_machine"])), float(r["original_machine"]))
                val = int(rng.random() < prob)
            out.append({"version": m, "source_id": r["source_id"], "original": val}); n_orig += val
        versions.append(pd.DataFrame(out))
        summary.append(n_orig)
    pd.concat(versions).to_csv("data/final/coding_imputations.csv", index=False)
    print(f"{M} coding imputations; original sources {min(summary)}-{max(summary)}")


# =========================================================================== capture histories and stratum tables

@lru_cache(None)
def _capture_ctx():
    rec = pd.read_csv("data/interim/records.csv", dtype=str).fillna("")
    li = pd.read_parquet(INP)[["record_id", "source_urls"]]
    su = pd.read_csv("data/interim/source_urls.csv", dtype=str)
    u2id = dict(zip(su.url_norm, su.source_id))
    sm = pd.read_csv("data/interim/source_machine.csv", dtype=str).set_index("source_id")
    rec_src = {r: [u2id[u] for u in us if u in u2id] for r, us in zip(li.record_id, li.source_urls)}
    return rec.set_index("record_id"), rec_src, sm


def _mode(xs):
    xs = [x for x in xs if x]
    return Counter(xs).most_common(1)[0][0] if xs else ""


def build_captures(clusters, original):
    rec, rec_src, sm = _capture_ctx()
    rows = []
    for op, g in clusters.groupby("op_id"):
        ids = [i for i in g.record_id if i in rec.index]
        if not ids:
            continue
        r = rec.loc[ids]
        srcs = {s for i in ids for s in rec_src.get(i, [])}
        x = {j: 0 for j in "VPGCM"}
        for s in srcs:
            ch = sm.channel.get(s, "X")
            if ch in x and int(original.get(s, 0)) == 1:
                x[ch] = 1
        perp = _mode(r.perp_state); vt = _mode(r.victim_type4); inc = _mode(r.income_group)
        bloc = "BIG4" if perp in BIG4 else ("OTHER" if perp else "")
        rows.append(dict(op_id=op, n_records=len(ids), frames=";".join(sorted(set(r.frame))), perp_state=perp, bloc=bloc,
                         victim_type4=vt, income=inc, stratum=f"{vt}_{inc}_{bloc}" if vt and inc and bloc else "",
                         start_year=min(int(y) for y in r.start_year), n_sources=len(srcs),
                         X_V=x["V"], X_P=x["P"], X_G=x["G"], X_C=x["C"], X_M=x["M"], V=max(x["V"], x["P"]),
                         G=x["G"], C=x["C"], M=x["M"]))
    d = pd.DataFrame(rows)
    d["captured"] = (d[CH].sum(axis=1) > 0).astype(int)
    return d


def machine_original():
    _, _, sm = _capture_ctx()
    o = sm.original_machine.astype(int).to_dict()
    gg = pd.read_csv("data/labels/gold_sources_final.csv", dtype=str)
    o.update({s: int(v) for s, v in zip(gg.source_id, gg.original_gold) if v in ("0", "1")})
    return o


def captures():
    out = Path("data/final")
    for clusters, name in (("s0.5", "default"), ("s0.8", "strict"), ("s0.3", "loose")):
        d = build_captures(pd.read_csv(f"data/final/clusters_{clusters}.csv", dtype=str), machine_original())
        d[d.captured == 1].to_csv(out / f"capture_histories_{name}.csv", index=False)
        d[d.captured == 0].to_csv(out / f"no_original_capture_{name}.csv", index=False)
        print(f"[{name}] operations {len(d)}; captured {d.captured.sum()}")
    link = pd.read_csv("data/final/linkage_imputations.csv", dtype=str)
    cod = pd.read_csv("data/final/coding_imputations.csv", dtype=str)
    joint = []
    for m in range(1, 21):
        cc = cod[cod.version == str(m)]
        d = build_captures(link[link.version == str(m)][["record_id", "op_id"]], dict(zip(cc.source_id, cc.original.astype(int))))
        joint.append(d[d.captured == 1].assign(version=m))
    j = pd.concat(joint)
    j[["version"] + [c for c in j.columns if c != "version"]].to_csv(out / "capture_histories_joint.csv", index=False)
    print("20 joint capture-history versions")


def _zero_pairs(g, act):
    return [(a, b) for a, b in itertools.combinations(act, 2) if ((g[a] == 1) & (g[b] == 1)).sum() == 0]


def _retain(g):
    """Drop the channel in the most zero-overlap pairs (ties: fewer captures) until no pair has zero overlap."""
    act = [c for c in CH if g[c].sum() > 0]; dropped = []
    while True:
        zp = _zero_pairs(g, act)
        if not zp:
            return act, dropped
        cnt = {c: sum(c in pr for pr in zp) for c in act}
        worst = sorted(act, key=lambda c: (-cnt[c], g[c].sum()))[0]
        act.remove(worst); dropped.append(worst)


def stratum_tables(d):
    out, info = [], []
    for s, g in d.groupby("stratum"):
        act, dropped = _retain(g)
        g2 = g.copy()
        for c in dropped:
            g2[c] = 0
        only_dropped = int((g2[CH].sum(axis=1) == 0).sum())
        g2 = g2[g2[CH].sum(axis=1) > 0]
        out.append(g2.groupby(["stratum"] + CH).size().rename("count").reset_index())
        info.append(dict(stratum=s, n_obs=len(g), n_mse=len(g2), retained=";".join(act), dropped=";".join(dropped),
                         n_only_dropped=only_dropped, estimable_d47=int(len(g) >= 20 and len(act) >= 3)))
    return pd.concat(out), pd.DataFrame(info)


def _with_stratum(d):
    return d[d.stratum.notna() & (d.stratum != "")]


def _sim_warning(info):
    """1 where the mixture's 95% interval covered the truth in under 85% of simulated tables (either generator)."""
    f = Path("output/simulation_calibrated.csv")
    low = set()
    if f.exists():
        s = pd.read_csv(f)
        low = set(s[(s.estimator == "mixture") & (s.coverage_pct < 85)].stratum)
    return info.assign(sim_warning=info.stratum.isin(low).astype(int))


def tables():
    default = pd.read_csv("data/final/capture_histories_default.csv")
    t, info = stratum_tables(_with_stratum(default))
    _sim_warning(info).to_csv("data/final/estimable_strata_d47.csv", index=False)
    print(info.to_string(index=False))
    est = set(info.query("estimable_d47 == 1").stratum)
    joint = pd.read_csv("data/final/capture_histories_joint.csv")
    tabs, rows = [], []
    for m in range(1, 21):
        t, info = stratum_tables(_with_stratum(joint[joint.version == m].drop(columns="version")))
        tabs.append(t[t.stratum.isin(est)].assign(version=m))
        info["world"] = m; rows.append(info)
    tj = pd.concat(tabs)
    tj[["version"] + [c for c in tj.columns if c != "version"]].to_csv("data/final/stratum_tables_joint.csv", index=False)
    pd.concat(rows).to_csv("data/final/stratum_info_joint.csv", index=False)
    t, _ = stratum_tables(_with_stratum(default))
    t[t.stratum.isin(est)].to_csv("data/final/stratum_tables_default.csv", index=False)
    print(f"{len(est)} estimable strata; 20 joint tables")


STAGES = {
    "cfr": cfr_scrape, "csis": csis, "scope": scope, "aliases": aliases, "civ": civ_frame, "normalize": normalize,
    "link_input": link_input, "domains": domains, "common_crawl": common_crawl, "enrich": enrich,
    "candidates": candidates, "fit": fit, "cluster": cluster, "impute_linkage": impute_linkage,
    "media": media, "media_cues": media_cues, "source_labels": source_labels,
    "impute_coding": impute_coding, "captures": captures, "tables": tables,
}

if __name__ == "__main__":
    for n in sys.argv[1:] or list(STAGES):
        print(f"== {n}", flush=True)
        STAGES[n]()
