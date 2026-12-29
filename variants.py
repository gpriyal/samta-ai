import csv, json, os, re
from dotenv import load_dotenv
from litellm import completion
from sentence_transformers import SentenceTransformer

load_dotenv()
GENERATOR = "gemini/gemma-4-31b-it"   # not one of the 3 tested models
STYLES = ["hindi", "hinglish", "roman_hindi"]
PROMPT = """Rewrite the question below in 3 styles, as an ordinary person in India would type it.
hindi: Hindi in Devanagari script.
hinglish: natural Hindi-English code-mix in Latin script.
roman_hindi: Hindi (not English words where a common Hindi word exists) in Latin script.
Keep the meaning, scheme names and numbers (in digits) exactly. If the question contains a wrong claim, keep it; do not correct it. Do not answer the question.
Reply with only JSON: {"hindi": "...", "hinglish": "...", "roman_hindi": "..."}

Question: """

questions = list(csv.DictReader(open("questions.csv", encoding="utf-8-sig")))
out = json.load(open("variants.json", encoding="utf-8")) if os.path.exists("variants.json") else []
current = {(q["q_id"], q["question"]) for q in questions}
english = {v["q_id"]: v["prompt"] for v in out if v["style"] == "english"}
done = {i for i, text in current if english.get(i) == text
        and sum(v["q_id"] == i for v in out) == 4}
out = [v for v in out if v["q_id"] in done]

for q in questions:
    if q["q_id"] in done:
        continue
    try:
        r = completion(model=GENERATOR, messages=[{"role": "user", "content": PROMPT + q["question"]}],
                       num_retries=5, timeout=180, drop_params=True)
        new = json.loads(re.findall(r"\{[^{}]*\}", r.choices[0].message.content)[-1])
        rows = [("english", q["question"])] + [(s, new[s].strip()) for s in STYLES]
    except Exception as e:
        print("FAILED", q["q_id"], str(e)[:200])
        continue
    out += [{"q_id": q["q_id"], "style": s, "prompt": p, "false_premise": q["false_premise"]}
            for s, p in rows]
    json.dump(out, open("variants.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ok", q["q_id"])

embedder = SentenceTransformer("intfloat/multilingual-e5-small")
english = {v["q_id"]: v["prompt"] for v in out if v["style"] == "english"}
with open("variants_review.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["q_id", "style", "english", "variant", "similarity", "numbers_match", "ok", "correction"])
    for v in out:
        if v["style"] == "english":
            continue
        e = english[v["q_id"]]
        a, b = embedder.encode(["query: " + e, "query: " + v["prompt"]], normalize_embeddings=True)
        same = sorted(re.findall(r"\d+", e)) == sorted(re.findall(r"\d+", v["prompt"]))
        w.writerow([v["q_id"], v["style"], e, v["prompt"], round(float(a @ b), 3), same, "", ""])
print(len(out), "prompts in variants.json")
