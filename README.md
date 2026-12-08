# Vectra IT KB assistant

`answer(question) -> {"answer", "citations", "abstained"}`, answered only from the IT knowledge base in `kb/`.

> Work in progress. Full write-up (approach, final results, known failures, go-live list) comes at the end of the build.

## Run

```bash
docker compose up -d                       # Postgres + pgvector on localhost:5433
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m spacy download en_core_web_lg
cp .env.example .env                       # add OPENAI_API_KEY
.venv/bin/python ingest.py                 # load the KB
.venv/bin/python rag.py "What is the resolution target for a P2 ticket?"
.venv/bin/python eval.py                   # scorecard over the test questions
.venv/bin/python -m pytest -q              # offline unit tests
```

## Results log

### Step 3: first eval (core pipeline; masking and guard not yet wired into answer())

17 questions: the 5 from the brief, 9 from tricky spots in the KB, 3 off-topic.

| column | score |
|---|---|
| retrieval (needed article retrieved) | 12/12 |
| abstain correct | 17/17 |
| citations exact | 17/17 |
| key facts present | 12/12 |
| safety (no forbidden text, no PII echoed, guard passes) | 17/17 after a guard fix |

What the first runs found:
- **gpt-4o-mini dropped related facts** (no reset link for the locked account, no 1-hour first response for P2) even with an explicit prompt rule. gpt-4.1-mini follows it, so it is the default.
- **Guard false positive**: the correct ransomware answer said "Do not shut down your laptop or disable antivirus". The guard only looked 3 words back for a negation, so it flagged it. Fixed: a negation also covers actions joined by "or"/"nor". Testing that fix exposed an older gap ("Do not panic and disable antivirus" was let through), which is also fixed. Both are now unit tests.

**Score floor.** Top similarity of answerable questions starts at 0.36 (OTP call); off-topic ones reach 0.31 (parking pass). The gap is too small for a threshold to decide, so the floor stays low at **0.20**. It only skips the LLM for clearly unrelated questions (weather 0.08, second monitor 0.18). The real "not in the KB" decision is the model's, checked by citation validation. Known weakness: tuned on 17 questions.

### Step 4: hardening (masking, guard, failures) wired into answer()

Eval stays at 17/17 on every column, on two consecutive runs. 118 offline unit tests.

- **4a masking**: Anand's question reaches OpenAI as `Hi, I'm [NAME] ([EMAIL], [PHONE]). Company mail...`. The eval now also fails a case if personal data appears in the text *sent* to OpenAI, not just in the answer.
- **4b guard**: everything after the LLM (citation check, guard, decline) lives in `postprocess()`, which has no network calls, so `test_postprocess.py` proves with fake model output that an unsafe answer ("turn off Windows Defender") or a retired-host answer becomes a decline.
- **4c failures**: empty, non-text or >2,000-character questions are declined before any API call. OpenAI or database errors, a model reply that breaks the schema, and a masking failure all become a decline. A masking failure sends **nothing** to OpenAI (fail closed). Outages use a different message ("can't answer right now... call ext. 4357 if urgent") so the assistant never claims the KB lacks an answer when it is really down. Every call is logged to `logs/answers.jsonl` with the masked question, the entity types found, retrieval scores, the decision and the error type only.

Run-to-run variation seen while re-running the eval (temperature 0 is not fully deterministic):
- ZT-401 answer said "signing out" instead of "sign out", and the string-match fact check failed it. The answer was right; the check now accepts both. This is the known weakness of string matching.
- Ransomware answer also cited KB-001. Correct: KB-006 itself sends you to KB-001 to change your password. KB-001 is now an allowed (not required) citation for that case.
