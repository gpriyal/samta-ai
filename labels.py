import csv, json, os, random, sqlite3

db = sqlite3.connect("samta.db")
facts = {(r["q_id"], int(float(r["item_id"]))): r["fact"]
         for r in csv.DictReader(open("checklist.csv", encoding="utf-8-sig")) if r["q_id"]}
HEAD = ["answer_id", "q_id", "style", "item_id", "fact", "question", "answer", "human_status"]

if not os.path.exists("labels_A.csv"):
    data = db.execute("""SELECT r.rowid, r.q_id, r.style, r.prompt, r.response FROM responses r
        JOIN scores s ON s.model=r.model AND s.prompt_hash=r.prompt_hash AND s.run=r.run WHERE r.run=0""").fetchall()
    random.seed(1)
    picked = []
    for style in ["english", "hindi", "hinglish", "roman_hindi"]:
        group = [d for d in data if d[2] == style]
        picked += random.sample(group, min(25, len(group)))
    random.shuffle(picked)
    for name, part in [("A", picked[:30] + picked[30:65]), ("B", picked[:30] + picked[65:])]:
        with open(f"labels_{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(HEAD)
            for rid, q, style, prompt, answer in part:
                for (fq, i), fact in facts.items():
                    if fq == q:
                        w.writerow([rid, q, style, i, fact, prompt, answer, ""])
    print("Made labels_A.csv and labels_B.csv. Fill human_status, then run this again.")
    raise SystemExit

def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum(sum(a == c for a, _ in pairs) * sum(b == c for _, b in pairs) for c in {x for p in pairs for x in p}) / n**2
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0

human = {}
for name in "AB":
    human[name] = {(int(r["answer_id"]), int(r["item_id"])): r["human_status"].strip().lower()
                   for r in csv.DictReader(open(f"labels_{name}.csv", encoding="utf-8-sig")) if r["human_status"].strip()}

judge = {}
for rid, verdict in db.execute("""SELECT r.rowid, s.verdict FROM responses r JOIN scores s
        ON s.model=r.model AND s.prompt_hash=r.prompt_hash AND s.run=r.run"""):
    for i in json.loads(verdict)["items"]:
        judge[(rid, i["item_id"])] = i["status"]

for name in "AB":
    pairs = [(v, judge[k]) for k, v in human[name].items()]
    if pairs:
        print(f"{name} vs judge: kappa {kappa(pairs)} on {len(pairs)} items")
both = [(v, human["B"][k]) for k, v in human["A"].items() if k in human["B"]]
if both:
    print(f"A vs B: kappa {kappa(both)} on {len(both)} items")
