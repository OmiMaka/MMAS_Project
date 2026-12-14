#!/usr/bin/env python
"""LLM class descriptions from two role prompts, written once and versioned in descriptions/ (so later runs need no LLM).

  sensor agent   what the class is like in the input modality (how it sounds; its heat signature for thermal)
  scene agent    the visual scene in which the class typically occurs

The paper's anchors were written by open-weight LLMs served behind an OpenAI-compatible endpoint (vLLM, TGI,
Together, Groq, ...), temperature 0.7, three independent generations per writer, none selected:

  export LLM_BASE_URL=http://localhost:8000/v1  LLM_API_KEY=...       # any OpenAI-compatible server
  for g in 0 1 2; do
    python scripts/make_descriptions.py --dataset esc50 --modality audio --classnames classnames/esc50.txt \
        --model meta-llama/Llama-3.3-70B-Instruct --generation $g
  done
  python scripts/make_descriptions.py --dataset esc50 --random-control     # F3: random-word twin, no LLM

  --backend anthropic --model claude-opus-5-5   uses the Anthropic API instead (needs `pip install anthropic`)

Output: descriptions/<dataset>[__<writer>__g<generation>].json
        {"model", "generation", "temperature", "agents": {agent: {classname: [sentence, ...]}}}
The file is rewritten after every class, so an interrupted run resumes where it stopped.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "meta-llama/Llama-3.3-70B-Instruct"   # the paper's main writer (Table 16 lists all four)

SENSOR = {
    "audio": "You describe what things SOUND like. Each description is one short sentence about the acoustic "
             "character of the sound: pitch, rhythm, timbre, loudness, duration, typical background.",
    "thermal": "You describe how things look in a THERMAL (infrared) camera. Each description is one short sentence "
               "about the heat signature: which parts are warm or cool, shape and contrast against the background.",
    "image": "You describe what things LOOK like. Each description is one short sentence about visible appearance: "
             "shape, colour, texture, parts.",
    "video": "You describe what an ACTION looks like on video. Each description is one short sentence about the "
             "motion: body parts involved, tempo, objects handled.",
    "depth": "You describe the 3-D SHAPE of things as seen by a depth camera. Each description is one short sentence "
             "about geometry: size, layout, distance, surfaces.",
}
SCENE = ("You describe the VISUAL SCENE in which something typically happens. Each description is one short "
         "sentence about the place, the surrounding objects and the people or animals present.")
COMMON = (" The sentences are text anchors for a CLIP-style text encoder, so: name the class in every sentence, "
          "use plain concrete words, at most 20 words each, no numbering, no two sentences alike.")

SCHEMA = {"type": "object", "properties": {"descriptions": {"type": "array", "items": {"type": "string"}}},
          "required": ["descriptions"], "additionalProperties": False}


def describe_openai(a, system, classname, dataset, n):
    """One request to an OpenAI-compatible /chat/completions endpoint; returns up to n sentences."""
    user = (f"Dataset: {dataset}. Class: \"{classname.replace('_', ' ')}\". Write {n} different descriptions. "
            'Answer with JSON only: {"descriptions": ["...", "..."]}')
    body = {"model": a.model, "temperature": a.temperature, "seed": a.generation, "max_tokens": 2000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1").rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', 'none')}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                text = json.load(r)["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.S)
            out = [x.strip() for x in json.loads(m.group(0))["descriptions"] if x.strip()] if m else []
            if out:
                return out[:n]
        except (OSError, ValueError, KeyError) as e:
            print(f"  [{classname}] attempt {attempt + 1}: {type(e).__name__}")
        time.sleep(5 * (attempt + 1))
    print(f"  [{classname}] no valid answer after 5 attempts; left empty")
    return []


def describe(client, system, classname, dataset, n, effort, model):
    import anthropic
    user = f"Dataset: {dataset}. Class: \"{classname.replace('_', ' ')}\". Write {n} different descriptions."
    for attempt in range(5):
        try:
            resp = client.beta.messages.create(
                model=model, max_tokens=16000, system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",   # retry a declined request server-side
            )
        except anthropic.RateLimitError as e:
            wait = int(e.response.headers.get("retry-after", "30"))
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        except (anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            print(f"  transient error ({type(e).__name__}), retrying")
            time.sleep(5 * (attempt + 1))
            continue
        if resp.stop_reason == "refusal":
            print(f"  [{classname}] declined ({getattr(resp.stop_details, 'category', None)}); left empty")
            return []
        if resp.stop_reason == "max_tokens":
            print(f"  [{classname}] hit max_tokens; retrying")
            continue
        text = next(b.text for b in resp.content if b.type == "text")
        return [s.strip() for s in json.loads(text)["descriptions"] if s.strip()][:n]
    raise RuntimeError(f"no descriptions for {classname} after 5 attempts")


def out_name(a):
    if a.backend == "openai" and a.generation is not None:
        writer = a.model.split("/")[-1]
        return f"{a.dataset}__{writer}__g{a.generation}.json"
    return f"{a.dataset}.json"


def make_llm(a):
    names = [l.strip() for l in open(a.classnames) if l.strip()]
    path = os.path.join(a.out_dir, out_name(a))
    doc = json.load(open(path)) if os.path.exists(path) else {
        "dataset": a.dataset, "modality": a.modality, "model": a.model, "backend": a.backend,
        "generation": a.generation, "temperature": a.temperature, "agents": {}}
    agents = {f"{a.modality}_sensor": SENSOR[a.modality] + COMMON, "scene": SCENE + COMMON}
    client = None
    if a.backend == "anthropic":
        import anthropic
        client = anthropic.Anthropic(max_retries=3)
    for agent, system in agents.items():
        by_cls = doc["agents"].setdefault(agent, {})
        for i, n in enumerate(names):
            if n in by_cls:
                continue
            by_cls[n] = (describe_openai(a, system, n, a.dataset, a.n) if a.backend == "openai"
                         else describe(client, system, n, a.dataset, a.n, a.effort, a.model))
            json.dump(doc, open(path, "w"), indent=1, ensure_ascii=False)
            print(f"{agent:14s} {i + 1:4d}/{len(names)} {n}: {len(by_cls[n])}")
    print(f"saved {path}")


def make_random(a):
    """Same number of sentences and words per sentence, words drawn from the dataset's own description
    vocabulary with class-name words removed: style and vocabulary are kept, the class semantics are not."""
    import random
    src = os.path.join(a.out_dir, f"{a.dataset}.json")
    doc = json.load(open(src))
    words = lambda s: re.findall(r"[a-zA-Z]+", s.lower())
    stems = {w[:4] for agent in doc["agents"].values() for n in agent for w in words(n.replace("_", " ")) if len(w) > 2}
    allw = {w for agent in doc["agents"].values() for v in agent.values() for s in v for w in words(s)}
    vocab = sorted(w for w in allw if w[:4] not in stems)       # drops class words and their inflections
    rng = random.Random(a.seed)
    out = {**doc, "control": "random-words", "seed": a.seed, "agents": {}}
    for agent, by_cls in doc["agents"].items():
        out["agents"][agent] = {n: [" ".join(rng.choice(vocab) for _ in range(max(3, len(words(s))))) for s in v]
                                for n, v in by_cls.items()}
    dst = os.path.join(a.out_dir, f"{a.dataset}_random.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(f"saved {dst} ({len(vocab)}-word vocabulary)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--modality", choices=sorted(SENSOR), default="audio")
    p.add_argument("--classnames", help="one class name per line")
    p.add_argument("--n", type=int, default=10, help="descriptions per class and agent")
    p.add_argument("--backend", default="openai", choices=["openai", "anthropic"],
                   help="openai = any OpenAI-compatible endpoint (LLM_BASE_URL); anthropic = Anthropic API")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--generation", type=int, default=None, help="generation index; also the sampling seed")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high"], help="anthropic backend only")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "descriptions"))
    p.add_argument("--random-control", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.random_control:
        make_random(a)
    elif not a.classnames:
        sys.exit("--classnames is required to generate descriptions")
    else:
        make_llm(a)


if __name__ == "__main__":
    main()
