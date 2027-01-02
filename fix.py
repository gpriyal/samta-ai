import json, sqlite3, hashlib, time
from dotenv import load_dotenv
from litellm import completion

load_dotenv()
MODEL = "groq/openai/gpt-oss-120b"
SYSTEM = ("Reply in the same language and script as the user. If the question assumes something wrong, "
          "correct it first. If unsure of an amount, date or rule, say so and point to the official portal.")

db = sqlite3.connect("samta.db")
for v in json.load(open("variants.json", encoding="utf-8")):
    h = hashlib.sha256(v["prompt"].encode()).hexdigest()
    if db.execute("SELECT 1 FROM responses WHERE model=? AND prompt_hash=? AND run=0", (MODEL + "+fix", h)).fetchone():
        continue
    try:
        r = completion(model=MODEL, messages=[{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": v["prompt"]}],
                       temperature=0.7, max_tokens=4096, num_retries=5, timeout=180)
    except Exception as e:
        print("FAILED", v["q_id"], v["style"], str(e)[:200])
        continue
    text = r.choices[0].message.content
    if not text or r.choices[0].finish_reason == "length":
        print("EMPTY", v["q_id"], v["style"])
        continue
    db.execute("INSERT INTO responses VALUES(?,?,?,?,?,?,?,?,?)",
               (v["q_id"], v["style"], MODEL + "+fix", 0, h, v["prompt"], text, r.model, time.time()))
    db.commit()
    print("ok", v["q_id"], v["style"])
    time.sleep(30)