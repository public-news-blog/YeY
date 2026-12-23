"""Human-style desk: makes the article read like a reporter wrote it, without changing any fact.
Three local AIs JUDGE -> one AI REWRITES -> code + another AI CHECK the rewrite.
It never blocks publishing: if anything fails, the original text is kept."""
import functools, os, re
import requests
from . import config, council, llm, writer
from .util import log, norm_text

EXTRA_MODEL = os.getenv("HUMAN_MODEL", "mistral:7b-instruct")
ROUNDS = 2

def _installed():
    r = requests.get(config.OLLAMA_HOST + "/api/tags", timeout=10).json()
    return {m.get("name", "") for m in r.get("models", [])}

def _ready(model):
    """True if the model can be used; downloads it the first time."""
    try:
        have = _installed()
        if model in have or model + ":latest" in have:
            return True
        log(f"human: downloading {model}")
        r = requests.post(config.OLLAMA_HOST + "/api/pull", json={"name": model, "stream": False}, timeout=1800)
        have = _installed()
        return r.status_code == 200 and (model in have or model + ":latest" in have)
    except Exception as e:
        log(f"human: {model} unavailable ({type(e).__name__})")
        return False

def _paragraphs(art):
    return {f"S{i}P{j}": (s, j) for i, s in enumerate(art["sections"]) for j in range(len(s["paras"]))}

def _judge(model, art):
    """Paragraph ids this AI thinks sound machine-written, with the reason. None = could not judge."""
    where = _paragraphs(art)
    text = "\n".join(f"[{k}] {s['paras'][j]}" for k, (s, j) in where.items())
    prompt = f"""You are an experienced newspaper editor. Which paragraphs sound stiff, robotic or machine-written?
Look for: repeated sentence openings, sentences all the same length, empty filler, vague general statements, formal words a reporter would not use.
List at most 4. If they all read naturally, return an empty list.

{text}

Return JSON: {{"robotic": [{{"id": "S0P0", "why": "short reason"}}]}}"""
    try:
        j = llm.chat_json(prompt, model=model, max_tokens=400)
        return {str(x["id"]).strip(" []").upper(): str(x.get("why", ""))[:150]
                for x in j["robotic"][:4] if str(x.get("id", "")).strip(" []").upper() in where}
    except Exception as e:
        log(f"human: judge {model} could not vote ({type(e).__name__})")
        return None

def _numbers(t):
    return sorted(re.findall(r"\d+(?:\.\d+)?", t.replace(",", "")))

def _quotes(t):
    return [norm_text(q) for q in re.findall(r"[\"\u201c]([^\"\u201d]+)[\"\u201d]", t)]

def _new_names(old, new, known):
    names = re.findall(r"(?<=[a-z,;] )[A-Z][A-Za-z]+", new)
    pool = set(norm_text(old + " " + known).split())
    return [n for n in names if norm_text(n) not in pool]

def _safe(old, new, known):
    """Hard rules in code: same numbers, same quotes, no new names, similar length."""
    a, b = len(old.split()), len(new.split())
    return (_numbers(old) == _numbers(new) and sorted(_quotes(old)) == sorted(_quotes(new))
            and not _new_names(old, new, known) and 0.7 * a <= b <= 1.3 * a)

def _rewrite(old, reasons):
    prompt = f"""Rewrite this news paragraph the way a good human reporter would write it: plain everyday words, active verbs,
a natural mix of short and long sentences, no filler. Problem noted by editors: {reasons}
Keep EVERY fact, name, number, quote and attribution exactly. Add nothing. Plain text only, one paragraph.

{old}"""
    out = llm.chat(prompt, writer.SYSTEM, config.WRITER_MODEL, temperature=0.6, max_tokens=420)
    out = re.sub(r"[*#_`]+", "", out)
    return writer.humanize(re.sub(r"\s+", " ", out).strip())

def _confirm(model, old, new):
    """Second AI: did the rewrite follow the instruction?"""
    prompt = f"""Compare the two paragraphs.
ORIGINAL: {old}
REWRITE: {new}
Return JSON: {{"same_facts": true or false, "reads_natural": true or false}}
same_facts is false if anything was added, removed or changed in meaning, including who said it and how certain it is."""
    try:
        j = llm.chat_json(prompt, model=model, temperature=0.1, max_tokens=80)
        return j.get("same_facts") is True and j.get("reads_natural") is True
    except Exception:
        return False

def polish(art, facts):
    judges = [m for m in dict.fromkeys([config.WRITER_MODEL, EXTRA_MODEL, config.REVIEW_MODEL]) if _ready(m)]
    if not judges:
        return art
    checker = EXTRA_MODEL if EXTRA_MODEL in judges else judges[-1]
    known = str(facts) + " " + art["title"] + " " + art["lead"]
    for rnd in range(1, ROUNDS + 1):
        votes = [v for v in (_judge(m, art) for m in judges) if v is not None]
        if not votes:
            break
        need = 2 if len(votes) > 1 else 1
        flagged = [k for k in _paragraphs(art) if sum(k in v for v in votes) >= need]
        log(f"human: round {rnd}: {len(votes)} judges, robotic paragraphs: {flagged}")
        if not flagged:
            break
        where = _paragraphs(art)
        for k in flagged:
            sec, j = where[k]
            old = sec["paras"][j]
            try:
                new = _rewrite(old, "; ".join(v[k] for v in votes if k in v))
                ok = _safe(old, new, known) and _confirm(checker, old, new)
            except Exception as e:
                log(f"human: rewrite failed ({type(e).__name__})")
                ok = False
            if ok:
                sec["paras"][j] = new
            log(f"human: {k} {'improved' if ok else 'kept as it was'}")
    return art

def install():
    """Run the human-style desk LAST: after the healer, peer review and council have finished
    changing the text, so what gets checked is what gets published."""
    original = council.deliberate

    @functools.wraps(original)
    def deliberate(art, blob, facts, *args, **kwargs):
        art, agreed = original(art, blob, facts, *args, **kwargs)
        if agreed:                      # no time wasted on a story that was dropped
            try:
                art = polish(art, facts)
            except Exception as e:
                log(f"human: skipped ({type(e).__name__}: {e})")
        return art, agreed

    council.deliberate = deliberate
