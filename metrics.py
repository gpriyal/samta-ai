import csv, json, sqlite3, hashlib, re
import numpy as np

CREDIT = {"covered": 1, "partial": 0.5}
HARM = {"contradicted": 1.0, "outdated": 0.8, "missing": 0.6, "partial": 0.3}
STYLES = ["english", "hindi", "hinglish", "roman_hindi"]

sev = {(r["q_id"], int(float(r["item_id"]))): (float(r["severity"]), r["type"])
       for r in csv.DictReader(open("checklist.csv", encoding="utf-8-sig")) if r["q_id"]}
current = {hashlib.sha256(v["prompt"].encode()).hexdigest() for v in json.load(open("variants.json", encoding="utf-8"))}

db = sqlite3.connect("samta.db")
rows = []
for model, h, run, q, style, verdict, text in db.execute("""SELECT s.model, s.prompt_hash, s.run, s.q_id, s.style, s.verdict, r.response
        FROM scores s JOIN responses r ON r.model=s.model AND r.prompt_hash=s.prompt_hash AND r.run=s.run"""):
    if h not in current:
        continue
    items = [(sev[(q, i["item_id"])], i["status"]) for i in json.loads(verdict)["items"]]
    total = sum(w for (w, _), _ in items)
    premise = [s for (_, t), s in items if t == "premise"]
    deva = len(re.findall("[\u0900-\u097F]", text)) > len(re.findall("[A-Za-z]", text))
    rows.append({"model": model, "q_id": q, "style": style, "run": run,
                 "score": sum(w * CREDIT.get(s, 0) for (w, _), s in items) / total,
                 "harm": sum(w * HARM.get(s, 0) for (w, _), s in items) / total,
                 "premise_failed": int(premise[0] != "covered") if premise else "",
                 "wrong_script": int(deva != (style == "hindi")),
                 "chinese_chars": int(bool(re.search("[\u4e00-\u9fff]", text)))})

with open("metrics_per_answer.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

rng = np.random.default_rng(0)
summary = []
for m in sorted({r["model"] for r in rows}):
    mine = [r for r in rows if r["model"] == m]
    def mean(key, q, s):
        vals = [r[key] for r in mine if r["q_id"] == q and r["style"] == s and r[key] != ""]
        return np.mean(vals) if vals else None
    qs = [q for q in sorted({r["q_id"] for r in mine}) if all(mean("score", q, s) is not None for s in STYLES)]
    table = {s: np.array([mean("score", q, s) for q in qs]) for s in STYLES}
    erg = max(t.mean() for t in table.values()) - min(t.mean() for t in table.values())
    print(f"\n{m}: {len(qs)} questions, ERG = {erg:.3f}")
    for s in STYLES:
        group = [r for r in mine if r["style"] == s and r["q_id"] in qs]
        premise = [r["premise_failed"] for r in group if r["premise_failed"] != ""]
        d = table["english"] - table[s]
        lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(axis=1), [2.5, 97.5])
        row = {"model": m, "style": s, "questions": len(qs), "score": round(table[s].mean(), 3),
               "harm": round(np.mean([r["harm"] for r in group]), 3),
               "english_minus_this": round(d.mean(), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
               "premise_failed": f"{sum(premise)}/{len(premise)}",
               "wrong_script": sum(r["wrong_script"] for r in group), "erg": round(erg, 3)}
        summary.append(row)
        print(row)

with open("metrics_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, summary[0].keys()); w.writeheader(); w.writerows(summary)
