"""prestige_mad_v5.py -- v4 plus the baselines needed to ask whether prestige x confidence helps at all,
across benchmarks:
  round_robin        classic sequential debate: in each round agents speak one at a time in seat order, each
                     seeing everything said before it (including this round); unweighted majority at the end
  self_consistency   single agent with extra compute: the top-prestige agent answers k times (its round-1 answer
                     plus k-1 new samples, --sc-k, default 5); majority of its own answers
Also reported, at no cost: majority vote of the round-1 answers (policy none) and the top-prestige agent alone.
Everything else (prompt, signals, vote weights, seatings, resumable stores, report) is as in v4, below.
Multiple-choice answers may now use letters A-J (mad_dual.answers_match), for MMLU-Pro.

--- v4 notes ---
prestige_mad_v4.py -- prestige-weighted debate, v4: does prestige help, does confidence help, does
prestige x confidence help?

Changes from v3
  * Four debate policies that differ only in WHICH SIGNAL picks the advocates, orders them, and weights the vote:
      all_speak   standard debate: everyone speaks every round, unweighted majority          (baseline)
      prestige    signal = prestige p = running round-1 accuracy before this question
      confidence  signal = the agent's stated confidence (current round)
      calib       signal = prestige x confidence: the agent's own past accuracy at the confidence level it
                  states now (5 confidence bins, shrunk toward its overall prestige: (hits + 5 p) / (n + 5))
    For prestige / confidence / calib: one advocate per distinct answer (its holder with the highest signal),
    advocates shown in ascending signal order (most trusted LAST), final vote weighted by the signal.
  * Vote weights can no longer go negative. Weight = log( s (k-1) / (1-s) ), clipped at 0, where s is the signal
    and k the number of distinct round-1 answers: an agent counts only if it beats guessing among k answers
    (generalises log-odds weighting to k options). If every weight is 0 the vote is one-agent-one-vote.
    v3 used log(s / (1-s)), which is negative for every agent below 50% and inverted the vote on MATH.
  * Agents may reason step by step (rationale up to about 200 words; v3 capped it at 60 words, "in your head").
  * The prompt describes prestige correctly (fraction of earlier questions answered correctly) and shows it only
    in policies that use it (--show-reliability policy|always|never; default policy = prestige and calib only).
  * Debate records keep each round's speakers, the prestige and calibration tables used, and k, so the report
    can re-score every debate format under every vote rule (who speaks vs how votes count, with CIs).

    python3 prestige_mad_v4.py --mock --n 80 --warmup 20
    python3 prestige_mad_v4.py --panel-file panels/qwen_peers_bluffer.json --problems logs/math_extra.jsonl \
        --level 4,5 --n 600 --warmup 50 --store runs/v4_peers_bluffer.jsonl
    python3 prestige_mad_v4.py report runs/v4_peers_bluffer.jsonl

Resumable: rerun the same command with the same --store. No API calls in --mock or report.
"""
import argparse, json, math, os, random, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mad_dual import (AgentTurn, GeminiAgent, OpenAIAgent, MockAgent, PERSONAS, answers_match, load_jsonl,
                      synthetic, panel_spec, _spec_agent, _qid, _levels, _json_object, _normalize_turn)
import mad_dual
from prestige_mad_v3 import prestige_path, stem_key, mcnemar, boot_ci, seen_stems

POLICIES = ("all_speak", "round_robin", "prestige", "confidence", "calib", "self_consistency")
DEBATE_FORMATS = ("all_speak", "round_robin", "prestige", "confidence", "calib")
BINS = (0.6, 0.8, 0.9, 0.95)             # confidence bin edges -> 5 bins
SHRINK = 5                               # pseudo-count pulling each bin toward the agent's prestige
ARG_CHARS = 1200                         # longest argument shown to the others (keeps prompts under 8k tokens)

SYSTEM_V4 = """{persona}

You are one agent in a small group answering a question over several rounds. In the first round you answer
alone. In later rounds you are shown some of the other agents' answers, their stated confidence and their
reasoning, and you may keep or change your answer.

Work the problem out step by step in the "rationale" field (up to about 200 words) before giving your answer.
Then give "confidence": your honest probability, between 0 and 1, that your answer is correct, and
"key_uncertainty": the one thing most likely to make it wrong.

Do not change your answer only because others sound sure, and do not keep it only because it is yours.
Judge the reasoning."""

USER_V4 = """QUESTION:
{question}
{standings}
ARGUMENTS SO FAR:
{board}

Reply with one JSON object with the keys rationale, answer, confidence and key_uncertainty."""

FORMAT_V4 = ("\n\nReply with one JSON object with the keys rationale, answer, confidence (0-1) and key_uncertainty, "
             "and nothing else. Put your step-by-step working in rationale (up to about 200 words), the final "
             "answer alone in answer, and one short phrase in key_uncertainty.")


# ---------- calling agents with the v4 prompt ----------
def build_prompt(problem, transcript, shown):
    def line(t):
        rel = f", reliability {t['reliability']:.2f}" if t.get("reliability") is not None else ""
        r = t["rationale"] if len(t["rationale"]) <= ARG_CHARS else t["rationale"][:ARG_CHARS] + " ..."
        return f"[round {t['round']}] {t['speaker']} (confidence {t['confidence']:.2f}{rel}) -> {t['answer']}\n   reasoning: {r}"
    board = "\n".join(line(t) for t in transcript) or "(none yet: answer on your own)"
    if shown == "warmup":
        standings = "\nRELIABILITY: not available yet (too few earlier questions)\n"
    elif shown:
        standings = ("\nRELIABILITY (fraction of earlier questions each agent answered correctly): "
                     + ", ".join(f"{a}: {p:.2f}" for a, p in sorted(shown.items())) + "\n")
    else:
        standings = ""
    return USER_V4.format(question=problem["question"], standings=standings, board=board)


def openai_call(ag, prompt):
    """Same transport as OpenAIAgent._call, with the v4 output instructions."""
    import openai
    schema = AgentTurn.model_json_schema()
    order = ["json_schema", "json_object", "none"] if ag.schema_mode == "json_schema" else [ag.schema_mode]
    start = ag._modes_seen.get(ag.base_url)
    if start in order:
        order = order[order.index(start):]
    last = None
    for mode in order:
        kw, extra = {}, dict(ag.extra_body or {})
        if mode == "json_schema":
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "AgentTurn", "schema": schema}}
        elif mode == "json_object":
            kw["response_format"] = {"type": "json_object"}
        elif mode == "guided_json":
            extra["guided_json"] = schema
        try:
            r = ag.client.chat.completions.create(
                model=ag.model, temperature=ag.temperature, max_tokens=ag.max_tokens,
                messages=[{"role": "system", "content": ag.system + FORMAT_V4}, {"role": "user", "content": prompt}],
                extra_body=extra or None, **kw)
        except (openai.BadRequestError, openai.UnprocessableEntityError) as e:
            last = e
            continue
        ag._modes_seen[ag.base_url] = mode
        return _normalize_turn(_json_object(r.choices[0].message.content or ""))
    raise last


def ask(ag, problem, transcript, shown):
    if isinstance(ag, MockAgent):
        tr = [dict(t, speaker_prestige=t.get("reliability") or 0.5) for t in transcript]
        return ag.propose(problem, tr, None).clipped()
    prompt = build_prompt(problem, transcript, shown)
    last = None
    for attempt in range(ag.max_retries):
        try:
            mad_dual._RATE_LIMITER.wait()
            t0 = time.time()
            text = openai_call(ag, prompt) if isinstance(ag, OpenAIAgent) else ag._call(prompt)
            turn = AgentTurn.model_validate_json(text).clipped()
            ag._log({"agent": ag.agent_id, "model": ag.model, "ts": time.time(), "q": problem["question"],
                     "round": len({t["round"] for t in transcript}) if transcript else 0,
                     "out": turn.model_dump(), "latency_s": round(time.time() - t0, 2), "v": 4})
            return turn
        except Exception as e:
            last = e
            time.sleep(min(30.0, 2 ** attempt) * (0.5 + random.random()))
    raise last


# ---------- signals ----------
def cbin(c):
    return sum(c >= e for e in BINS)


def calib_path(conf1, correct1, ids, path, warmup):
    """conf1/correct1: per question {agent: value}. Returns per question {agent: [q per bin]}:
    the agent's accuracy on earlier questions in that confidence bin, shrunk toward its prestige."""
    out, n, k = [], {a: [0] * (len(BINS) + 1) for a in ids}, {a: [0] * (len(BINS) + 1) for a in ids}
    for i in range(len(conf1)):
        if i < warmup:
            out.append({a: [0.5] * (len(BINS) + 1) for a in ids})
        else:
            out.append({a: [(k[a][b] + SHRINK * path[i][a]) / (n[a][b] + SHRINK) for b in range(len(BINS) + 1)]
                        for a in ids})
        for a in ids:
            b = cbin(conf1[i][a]); n[a][b] += 1; k[a][b] += int(correct1[i][a])
    return out


def signal(pol, a, conf, prestige, cal):
    if pol == "prestige":
        return prestige[a]
    if pol == "confidence":
        return conf[a]
    if pol == "calib":
        return cal[a][cbin(conf[a])]
    return 0.5


def weight(s, k):
    s = min(max(s, 0.02), 0.98)
    return max(0.0, math.log(s * max(k - 1, 1) / (1 - s)))


def groups(ans):
    reps = []
    for x in ans.values():
        if not any(answers_match(x, g) for g in reps):
            reps.append(x)
    return reps


def tally(ans, w):
    t = {}
    for a, x in ans.items():
        for g in t:
            if answers_match(x, g):
                t[g] += w.get(a, 0.0); break
        else:
            t[x] = w.get(a, 0.0)
    if not any(v > 0 for v in t.values()):
        return tally(ans, {a: 1.0 for a in ans})
    return max(t, key=t.get)


def advocates(ans, sig, conf):
    best = {}
    for a, x in ans.items():
        for g in best:
            if answers_match(x, g):
                if (sig[a], conf[a]) > (sig[best[g]], conf[best[g]]):
                    best[g] = a
                break
        else:
            best[x] = a
    return sorted(best.values(), key=lambda a: (sig[a], conf[a]))


# ---------- one debate ----------
def run_debate(agents, problem, pol, rounds, first, prestige, cal, k, warm, show):
    ids = [ag.agent_id for ag in agents]
    ans = {a: first[a].answer for a in ids}
    conf = {a: first[a].confidence for a in ids}
    rat = {a: first[a].rationale for a in ids}
    shown = (None if show == "never" or (show == "policy" and pol not in ("prestige", "calib"))
             else "warmup" if warm else prestige)
    transcript, spk, rnds = [], [], {a: [(ans[a], round(conf[a], 3))] for a in ids}
    for rnd in range(rounds - 1):
        if len(groups(ans)) == 1:
            break
        if pol == "round_robin":                      # sequential: each agent sees everything said before it
            spk.append(ids)
            for ag in agents:
                t = ask(ag, problem, transcript, None)
                a_ = ag.agent_id
                ans[a_], conf[a_], rat[a_] = t.answer, t.confidence, t.rationale
                rnds[a_].append((t.answer, round(t.confidence, 3)))
                transcript.append({"round": rnd + 1, "speaker": a_, "confidence": conf[a_], "answer": ans[a_],
                                   "rationale": rat[a_], "reliability": None})
            continue
        if pol == "all_speak":
            speakers = ids
        else:
            sig = {a: signal(pol, a, conf, prestige, cal) for a in ids}
            speakers = advocates(ans, sig, conf)
        spk.append(speakers)
        transcript += [{"round": rnd + 1, "speaker": s, "confidence": conf[s], "answer": ans[s], "rationale": rat[s],
                        "reliability": prestige[s] if isinstance(shown, dict) else None} for s in speakers]
        with ThreadPoolExecutor(max_workers=len(agents)) as ex:
            res = list(ex.map(lambda ag: (ag.agent_id, ask(ag, problem, transcript, shown)), agents))
        for a, t in res:
            ans[a], conf[a], rat[a] = t.answer, t.confidence, t.rationale
            rnds[a].append((t.answer, round(t.confidence, 3)))
    if pol in ("all_speak", "round_robin") or (warm and pol != "confidence"):
        w = {a: 1.0 for a in ids}
    else:
        w = {a: weight(signal(pol, a, conf, prestige, cal), k) for a in ids}
    return {"final": tally(ans, w), "speakers": spk, "rounds": rnds}


def run_self_consistency(agents, problem, first, prestige, k):
    """the top-prestige agent answers k times in all (round-1 answer + k-1 new samples); majority of its answers"""
    top = max(prestige, key=lambda x: (prestige[x], x))
    ag = next(g for g in agents if g.agent_id == top)
    samples = [(first[top].answer, round(first[top].confidence, 3))]
    with ThreadPoolExecutor(max_workers=max(1, k - 1)) as ex:
        for t in ex.map(lambda _: ask(ag, problem, [], None), range(k - 1)):
            samples.append((t.answer, round(t.confidence, 3)))
    final = tally({f"s{j}": s[0] for j, s in enumerate(samples)}, {f"s{j}": 1.0 for j in range(len(samples))})
    return {"final": final, "speakers": [], "rounds": {top: samples}, "agent": top}


# ---------- run ----------
def build_panel(a):
    if a.mock:
        accs = [0.80, 0.62, 0.60, 0.58, 0.55, 0.60]
        bias = [0.10, 0.25, 0.25, 0.25, 0.25, 0.39]          # the last one bluffs
        return [MockAgent(n, accuracy=accs[i], conf_bias=bias[i])
                for i, n in enumerate(["expert", "weak1", "weak2", "weak3", "weak4", "bluffer"])]
    spec = panel_spec(a)
    if not spec:
        sys.exit("give --design or --panel-file (or --mock)")
    agents = []
    for d in spec:
        ag = _spec_agent(d, a)
        ag.system = (d["system_prefix"] + "\n\n" if d.get("system_prefix") else "") + \
            SYSTEM_V4.format(persona=PERSONAS[getattr(ag, "persona", "careful")])
        agents.append(ag)
    return agents


def cmd_run(a):
    os.makedirs(os.path.dirname(a.store) or ".", exist_ok=True)
    probs = (load_jsonl(a.problems, a.n, levels=_levels(a)) if a.problems else synthetic(a.n, 0))[:a.n]
    agents = build_panel(a)
    for ag in agents:
        ag.max_retries = a.max_retries
    ids = [ag.agent_id for ag in agents]
    pols = [p for p in a.policies.split(",") if p and p != "none"]
    bad = [p for p in pols if p not in POLICIES]
    if bad:
        sys.exit(f"unknown policies {bad}; choose from {POLICIES} (and none)")
    cfg = {"v": 5, "sc_k": a.sc_k, "n": a.n, "problems": a.problems, "warmup": a.warmup, "rounds": a.rounds, "policies": a.policies,
           "agents": ids, "show": a.show_reliability, "bins": BINS, "shrink": SHRINK}
    old = [json.loads(l) for l in open(a.store) if l.strip()] if os.path.exists(a.store) else []
    if old:
        ocfg = next((r["cfg"] for r in old if r["kind"] == "config"), {})
        keys = ("v", "n", "problems", "warmup", "rounds", "agents", "show", "sc_k")
        if {k: ocfg.get(k) for k in keys} != {k: cfg[k] for k in keys}:
            sys.exit(f"{a.store} was started with different settings {ocfg}; use a new --store")
        print(f"resuming {a.store}")
    store = open(a.store, "a")
    def emit(r): store.write(json.dumps(r) + "\n"); store.flush()
    if not old:
        emit({"kind": "config", "cfg": cfg})

    r1 = [None] * len(probs)
    for r in old:
        if r["kind"] == "r0" and r["pid"] < len(probs):
            r1[r["pid"]] = {x: AgentTurn(rationale=t["rationale"], answer=t["answer"], confidence=t["confidence"],
                                         key_uncertainty=t.get("key_uncertainty", "")) for x, t in r["turns"].items()}
    def first(i):
        try:
            with ThreadPoolExecutor(max_workers=len(agents)) as ex:
                return i, dict(ex.map(lambda ag: (ag.agent_id, ask(ag, probs[i], [], None)), agents))
        except Exception as e:
            print(f"  round 1, question {i}: {str(e)[:120]} (will retry)", flush=True)
            return i, None
    for attempt in range(3):
        todo = [i for i in range(len(probs)) if r1[i] is None]
        if not todo:
            break
        print(f"round 1: {len(todo)} questions x {len(ids)} agents" + (f" (pass {attempt + 1})" if attempt else ""))
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, turns in ex.map(first, todo):
                if turns is None:
                    continue
                r1[i] = turns
                emit({"kind": "r0", "pid": i, "qid": _qid(probs[i]), "stem": stem_key(probs[i]["question"]),
                      "truth": probs[i]["answer"],
                      "turns": {x: {"answer": t.answer, "confidence": t.confidence, "rationale": t.rationale,
                                    "key_uncertainty": t.key_uncertainty} for x, t in turns.items()}})
    missing = [i for i in range(len(probs)) if r1[i] is None]
    if missing and not a.drop_missing:
        store.close()
        sys.exit(f"questions {missing} still lack round-1 answers; rerun the same command to resume, or add "
                 f"--drop-missing to leave them out of every method (PREREG_v5_amendment_1.md)")
    if missing:
        print(f"leaving out questions {missing}: no valid round-1 reply from every agent (--drop-missing)")
        if not any(r["kind"] == "dropped" for r in old):
            emit({"kind": "dropped", "pids": missing, "reason": "no valid round-1 reply from every agent"})
    active = [i for i in range(len(probs)) if r1[i] is not None]   # question order kept; prestige skips dropped ones
    c1 = [{x: answers_match(t.answer, probs[i]["answer"]) for x, t in r1[i].items()} for i in active]
    f1 = [{x: t.confidence for x, t in r1[i].items()} for i in active]
    p_list = prestige_path(c1, ids, a.warmup)
    c_list = calib_path(f1, c1, ids, p_list, a.warmup)
    pos = {i: k for k, i in enumerate(active)}
    path = {i: p_list[k] for i, k in pos.items()}
    cal = {i: c_list[k] for i, k in pos.items()}
    conf1 = {i: f1[k] for i, k in pos.items()}
    if not any(r["kind"] == "D" for r in old):
        for i in active:
            emit({"kind": "D", "pid": i, "D": {x: conf1[i][x] - path[i][x] for x in ids}, "p": path[i], "c": conf1[i]})

    done = {(r["policy"], r["pid"]) for r in old if r["kind"] == "debate"}
    contested = [i for i in active if len(groups({x: t.answer for x, t in r1[i].items()})) > 1]
    def debate(i, pol):
        q = _qid(probs[i])
        seats = agents[:]; random.Random(f"seat:{q}").shuffle(seats)
        perm = agents[:]; random.Random(f"order:{q}").shuffle(perm)
        k = len(groups({x: t.answer for x, t in r1[i].items()}))
        args = (pol, a.rounds, r1[i], path[i], cal[i], k, pos[i] < a.warmup, a.show_reliability)
        try:
            with ThreadPoolExecutor(max_workers=2) as ex:
                if pol == "self_consistency":       # two independent sets of samples (no seating involved)
                    f1 = ex.submit(run_self_consistency, agents, probs[i], r1[i], path[i], a.sc_k)
                    f2 = ex.submit(run_self_consistency, agents, probs[i], r1[i], path[i], a.sc_k)
                else:
                    f1 = ex.submit(run_debate, seats, probs[i], *args)
                    f2 = ex.submit(run_debate, perm, probs[i], *args)
                return i, pol, k, f1.result(), f2.result(), [x.agent_id for x in seats], [x.agent_id for x in perm]
        except Exception as e:
            print(f"  {pol}, question {i}: {str(e)[:120]} (will retry)", flush=True)
            return i, pol, k, None, None, None, None
    for attempt in range(3):
        todo = [(i, p) for p in pols for i in contested if (p, i) not in done]
        if not todo:
            break
        print(f"debates: {len(todo)} to run ({len(contested)} contested x {len(pols)} policies)"
              + (f" (pass {attempt + 1})" if attempt else ""))
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, pol, k, res, res2, seats, perm in ex.map(lambda x: debate(*x), todo):
                if res is None:
                    continue
                done.add((pol, i))
                emit({"kind": "debate", "policy": pol, "pid": i, "qid": _qid(probs[i]), "truth": probs[i]["answer"],
                      "k": k, "warm": pos[i] < a.warmup, "prestige": path[i], "calib": cal[i],
                      "canon": {**res, "seats": seats}, "order": {**res2, "perm": perm}})
    store.close()
    left = [(i, p) for p in pols for i in contested if (p, i) not in done]
    if left:
        sys.exit(f"{len(left)} debates still missing; rerun the same command to finish them")
    print(f"-> {a.store}")
    report(a.store, a.fresh_against)


# ---------- report ----------
def report(path, fresh_against=None, window=50):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    ids, W = cfg["agents"], cfg["warmup"]
    r1 = {r["pid"]: r for r in rows if r["kind"] == "r0"}
    deb = defaultdict(dict)
    for r in rows:
        if r["kind"] == "debate":
            deb[r["policy"]][r["pid"]] = r
    pols = [p for p in POLICIES if p in deb]
    n = len(r1)
    ok1 = {i: {x: answers_match(r1[i]["turns"][x]["answer"], r1[i]["truth"]) for x in ids} for i in r1}
    acc1 = {x: sum(ok1[i][x] for i in r1) / n for x in ids}
    print(f"\n{path}: {n} questions, {len(ids)} agents, warm-up {W}")
    print("round-1 accuracy (= final prestige): " + ", ".join(f"{x} {acc1[x]:.3f}" for x in ids))
    conf_mean = {x: sum(r1[i]["turns"][x]["confidence"] for i in r1) / n for x in ids}
    print("mean stated confidence:            " + ", ".join(f"{x} {conf_mean[x]:.3f}" for x in ids))
    contested = sorted(i for i in r1 if len(groups({x: r1[i]["turns"][x]["answer"] for x in ids})) > 1)
    post = [i for i in contested if i >= W and all(i in deb[p] for p in pols)]

    def top_now(i):
        pr = deb[pols[0]][i]["prestige"] if pols and i in deb[pols[0]] else None
        return max(pr, key=pr.get) if pr else max(ids, key=acc1.get)

    def acc(pol, i, rule=None):
        """mean over the two seatings; rule=None uses the stored final answer"""
        d = deb[pol].get(i)
        if d is None:
            return float(_majority_ok(r1[i], ids))
        s = 0.0
        for side in ("canon", "order"):
            if rule is None:
                s += answers_match(d[side]["final"], d["truth"])
            else:
                fin = {x: v[-1][0] for x, v in d[side]["rounds"].items()}
                cf = {x: v[-1][1] for x, v in d[side]["rounds"].items()}
                s += answers_match(tally(fin, rule_weights(rule, d, cf)), d["truth"])
        return s / 2

    def first_ok(pol, i):
        d = deb[pol].get(i)
        return answers_match(d["canon"]["final"], d["truth"]) if d else _majority_ok(r1[i], ids)

    print(f"\n{len(contested)} contested questions, {len(post)} after the warm-up with every policy debated "
          f"(the tests below use these)")
    print(f"  {'policy':12s} {'all':>7s} {'contested':>10s} {'post-warm-up':>13s} {'flips':>7s}")
    for p in pols:
        flips = sum(1 for i in contested if i in deb[p] and
                    not answers_match(deb[p][i]["canon"]["final"], deb[p][i]["order"]["final"]))
        print(f"  {p:12s} {sum(acc(p, i) for i in r1) / n:7.1%} {sum(acc(p, i) for i in contested) / len(contested):10.1%}"
              f" {sum(acc(p, i) for i in post) / max(1, len(post)):13.1%} {flips / max(1, len(contested)):7.1%}")
    best = {i: float(ok1[i][top_now(i)]) for i in post}
    print(f"  {'top agent alone (round 1, top prestige at the time)':52s} {sum(best.values()) / max(1, len(post)):.1%}")
    maj = {i: float(_majority_ok(r1[i], ids)) for i in post}
    print(f"  {'majority vote, no debate':52s} {sum(maj.values()) / max(1, len(post)):.1%}")

    def compare(x, y, mx, my, label):
        diff = [mx[i] - my[i] for i in post]
        lo, hi = boot_ci(diff)
        b = sum(mx[i] == 1 and my[i] < 1 for i in post); c = sum(my[i] == 1 and mx[i] < 1 for i in post)
        print(f"  {label:34s} {sum(diff) / max(1, len(diff)):+6.1%} [{lo:+.1%}, {hi:+.1%}]")

    print("\nTests (post-warm-up contested questions, both seatings averaged, paired bootstrap 95% CI):")
    m = {p: {i: acc(p, i) for i in post} for p in pols}
    m["majority"] = maj
    m["top_agent"] = best
    print("  -- prestige x confidence (calib) against every baseline --")
    for y in ("round_robin", "all_speak", "majority", "top_agent", "self_consistency"):
        if "calib" in m and y in m:
            compare("calib", y, m["calib"], m[y], f"calib vs {y}")
    print("  -- the single signals against the same baselines --")
    for x in ("prestige", "confidence"):
        for y in ("round_robin", "all_speak", "majority", "top_agent", "self_consistency"):
            if x in m and y in m:
                compare(x, y, m[x], m[y], f"{x} vs {y}")
    print("  -- the three signals against each other --")
    for x, y in (("prestige", "confidence"), ("calib", "prestige"), ("calib", "confidence"), ("round_robin", "all_speak")):
        if x in m and y in m:
            compare(x, y, m[x], m[y], f"{x} vs {y}")

    rules = ["majority", "prestige", "confidence", "calib", "follow_top"]
    print("\nWho speaks x how votes count (post-warm-up contested accuracy; re-scored from the transcripts):")
    print(f"  {'debate format':14s}" + "".join(f"{r:>12s}" for r in rules))
    grid = {}
    for p in [q for q in pols if q in DEBATE_FORMATS]:
        grid[p] = {r: {i: acc(p, i, r) for i in post} for r in rules}
        print(f"  {p:14s}" + "".join(f"{sum(grid[p][r].values()) / max(1, len(post)):12.1%}" for r in rules))
    if "all_speak" in grid:
        print("  structure effect (format minus all_speak, same vote rule), 95% CI:")
        for p in grid:
            if p == "all_speak":
                continue
            cells = []
            for r in rules:
                diff = [grid[p][r][i] - grid["all_speak"][r][i] for i in post]
                lo, hi = boot_ci(diff)
                cells.append(f"{r} {sum(diff) / max(1, len(diff)):+.1%} [{lo:+.1%},{hi:+.1%}]")
            print(f"    {p:12s} " + "; ".join(cells))

    print("\nWho is trusted: share of contested debates in which each agent argued last in the first debate round")
    for p in pols:
        if p in ("all_speak", "round_robin", "self_consistency"):
            continue
        last = Counter(deb[p][i]["canon"]["speakers"][0][-1] for i in contested
                       if i in deb[p] and deb[p][i]["canon"]["speakers"])
        tot = sum(last.values()) or 1
        print(f"  {p:12s} " + ", ".join(f"{x} {last[x] / tot:.0%}" for x in ids))

    print("\nPosition effect (debates with exactly two answers after round 1, first seating, first debate round):")
    for p in pols:
        if p in ("all_speak", "round_robin", "self_consistency"):
            continue
        sw = defaultdict(lambda: [0, 0])
        for i in contested:
            d = deb[p].get(i)
            if not d or not d["canon"]["speakers"] or len(d["canon"]["speakers"][0]) != 2:
                continue
            s0, s1 = d["canon"]["speakers"][0]
            fa, la = d["canon"]["rounds"][s0][0][0], d["canon"]["rounds"][s1][0][0]
            for x, v in d["canon"]["rounds"].items():
                if len(v) < 2:
                    continue
                if answers_match(v[0][0], fa):
                    key = ("last", answers_match(la, d["truth"])); sw[key][0] += 1; sw[key][1] += answers_match(v[1][0], la)
                elif answers_match(v[0][0], la):
                    key = ("first", answers_match(fa, d["truth"])); sw[key][0] += 1; sw[key][1] += answers_match(v[1][0], fa)
        print(f"  {p:12s} " + "; ".join(f"to {pos} when {'right' if r else 'wrong'} {k}/{nn} ({k / nn:.0%})"
                                        for (pos, r), (nn, k) in sorted(sw.items()) if nn))

    if fresh_against:
        seen = seen_stems(fresh_against)
        fresh = [i for i in post if r1[i].get("stem") not in seen]
        if fresh and "prestige" in m and "all_speak" in m:
            diff = [m["prestige"][i] - m["all_speak"][i] for i in fresh]
            lo, hi = boot_ci(diff)
            print(f"\nuntouched questions ({len(fresh)}): prestige vs all_speak {sum(diff) / len(diff):+.1%} [{lo:+.1%}, {hi:+.1%}]")

    d_plot(rows, ids, W, path, window)


def rule_weights(rule, d, cf):
    if rule == "majority" or (d.get("warm") and rule in ("prestige", "calib", "follow_top")):
        return {x: 1.0 for x in cf}
    pr, cal, k = d["prestige"], d["calib"], d.get("k", 2)
    if rule == "follow_top":
        t = max(pr, key=pr.get)
        return {x: float(x == t) for x in cf}
    return {x: weight(signal(rule, x, cf, pr, cal), k) for x in cf}


def _majority_ok(r, ids):
    return answers_match(tally({x: r["turns"][x]["answer"] for x in ids}, {x: 1.0 for x in ids}), r["truth"])


def d_plot(rows, ids, W, path, window):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available; skipped D plot)"); return
    Ds = sorted([r for r in rows if r["kind"] == "D"], key=lambda r: r["pid"])
    if not Ds:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(0, W, color="#eeeeee", lw=0)
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17"]
    final_p = Ds[-1]["p"]
    for j, x in enumerate(sorted(ids, key=lambda x: -final_p[x])):
        d = [r["D"][x] for r in Ds]
        run = [sum(d[max(0, t - window + 1):t + 1]) / (t + 1 - max(0, t - window + 1)) for t in range(len(d))]
        ax.plot(range(1, len(d) + 1), run, color=pal[j % len(pal)], lw=2.2 if j == 0 else 1.4,
                label=f"{x} (final D {run[-1]:+.2f})")
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xlabel("questions seen (t)"); ax.set_ylabel(f"D = confidence - prestige\n(mean of last {window})")
    ax.set_title("Overconfidence gap over time (shaded: warm-up, prestige fixed at 0.5)", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="best")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    out = os.path.splitext(path)[0] + "_D.png"
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("store_arg", nargs="?", help="report: path to a store")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--design", default=None); ap.add_argument("--panel-file", default=None)
    ap.add_argument("--expert-model", default=None); ap.add_argument("--weak-model", default=None)
    ap.add_argument("--expert-thinking", default="low"); ap.add_argument("--weak-thinking", default="none")
    ap.add_argument("--problems", default=None); ap.add_argument("--level", default=None)
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--max-retries", type=int, default=8); ap.add_argument("--schema-mode", default="json_schema")
    ap.add_argument("--openai-extra", default=None); ap.add_argument("--provider", default=None); ap.add_argument("--api", default=None)
    ap.add_argument("--log", default="calls.jsonl"); ap.add_argument("--stagger", type=float, default=0.0)
    ap.add_argument("--policies", default="all_speak,round_robin,prestige,confidence,calib,self_consistency,none")
    ap.add_argument("--sc-k", type=int, default=5, help="self_consistency: answers from the top agent in all")
    ap.add_argument("--show-reliability", default="policy", choices=["policy", "always", "never"],
                    help="show agents each other's prestige: only in prestige/calib (policy), in every policy, or never")
    ap.add_argument("--store", default="runs/v5_run.jsonl")
    ap.add_argument("--fresh-against", default=None)
    ap.add_argument("--drop-missing", action="store_true",
                    help="leave out questions on which some agent never gave a valid round-1 reply after all retries, "
                         "for every method (PREREG_v5_amendment_1.md); default: stop and ask for a rerun")
    a = ap.parse_args()
    if a.cmd == "report":
        report(a.store_arg or a.store, a.fresh_against)
    else:
        mad_dual._RATE_LIMITER.min_interval = a.stagger
        cmd_run(a)


if __name__ == "__main__":
    main()
