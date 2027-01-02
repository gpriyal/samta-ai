import csv, json, sqlite3, collections

db = sqlite3.connect("samta.db")
judge = {(rid, i["item_id"]): i["status"]
         for rid, v in db.execute("""SELECT r.rowid, s.verdict FROM responses r JOIN scores s
             ON s.model=r.model AND s.prompt_hash=r.prompt_hash AND s.run=r.run""")
         for i in json.loads(v)["items"]}

def read(name):
    return {(int(r["answer_id"]), int(r["item_id"])): r for r in
            csv.DictReader(open(f"labels_{name}.csv", encoding="utf-8-sig")) if r["human_status"].strip()}

def status(r):
    return r["human_status"].strip().lower()

def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum(sum(a == c for a, _ in pairs) * sum(b == c for _, b in pairs) for c in {x for p in pairs for x in p}) / n**2
    return round((po - pe) / (1 - pe), 3)

A, B = read("A"), read("B")
human = {**B, **A}
# leave out shared items where A and B disagree
human = {k: r for k, r in human.items() if not (k in A and k in B and status(A[k]) != status(B[k]))}
pairs = [(status(r), judge[k]) for k, r in human.items()]
print(len(pairs), "items")
print("kappa, all labels:", kappa(pairs))
print("kappa, covered vs not:", kappa([(a == "covered", b == "covered") for a, b in pairs]))
print("(human, judge) disagreements:", collections.Counter(p for p in pairs if p[0] != p[1]).most_common())

with open("disagreements.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["q_id", "style", "fact", "human", "judge", "answer"])
    for k, r in human.items():
        if status(r) != judge[k]:
            w.writerow([r["q_id"], r["style"], r["fact"], status(r), judge[k], r["answer"]])
