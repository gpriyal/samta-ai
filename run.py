import json, sqlite3, hashlib, time
from dotenv import load_dotenv
from litellm import completion

load_dotenv()

MODELS = [
    "gemini/gemini-3.5-flash-lite",     # closed
    "groq/openai/gpt-oss-120b",         # open
    "sarvam/sarvam-105b",               # India-focused
]
RUNS = 1

import sys
MODELS = [m for m in MODELS if m.startswith(sys.argv[1])]
SCHEMES = sys.argv[2:]

db = sqlite3.connect("samta.db")
db.execute("""CREATE TABLE IF NOT EXISTS responses(
    q_id TEXT, style TEXT, model TEXT, run INT, prompt_hash TEXT,
    prompt TEXT, response TEXT, model_version TEXT, ts REAL,
    PRIMARY KEY(model, prompt_hash, run))""")

for v in [x for x in json.load(open("variants.json", encoding="utf-8")) if x["q_id"][:3] in SCHEMES]:
    h = hashlib.sha256(v["prompt"].encode()).hexdigest()
    for model in MODELS:
        for run in range(RUNS):
            if db.execute("SELECT 1 FROM responses WHERE model=? AND prompt_hash=? AND run=?",
                          (model, h, run)).fetchone():
                continue
            extra = {"extra_body": {"reasoning_effort": None}} if model.startswith("sarvam") else {}
            try:
                r = completion(model=model, messages=[{"role": "user", "content": v["prompt"]}],
                               temperature=0.7, max_tokens=2048 if model.startswith("gemini") else 4096, num_retries=5, timeout=180, drop_params=True, **extra)
            except Exception as e:
                print("FAILED", v["q_id"], v["style"], model, run, str(e)[:200])
                continue
            text = r.choices[0].message.content
            if not text or r.choices[0].finish_reason == "length":
                print("EMPTY", v["q_id"], v["style"], model, run)
                continue
            db.execute("INSERT INTO responses VALUES(?,?,?,?,?,?,?,?,?)",
                       (v["q_id"], v["style"], model, run, h, v["prompt"], text, r.model, time.time()))
            db.commit()
            print("ok", v["q_id"], v["style"], model, run)
