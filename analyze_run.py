"""Apply the pre-registered rules to the run output. No model, no GPU.

    python analyze_run.py            # expects ./out/ from the notebook

Reads `out/topk.csv.gz`, `out/expletive_ranks.csv.gz`, `out/behaviour.csv`, `out/env.json`.
Writes its tables to `out/analysis/` and prints the readable summary.

WHAT THIS FILE IS ALLOWED TO DO
-------------------------------
Apply `prediction.md` §5 and §6 exactly as written, and nothing else. It contains **no affect
lexicon** for the lens analysis -- no hedging list, no caution list, no formality list. Adding one is
an amendment under §10, not a tweak. The read is open: take the set difference, apply the persistence
requirement, strip echoes, and describe what is left.

The reason is not fastidiousness. A lens over a ~262k vocabulary contains some member of any semantic
field you care to nominate, at some rank, at some layer. Scoring for a pre-named affect finds it every
time. The only honest form of "toward what" is set difference with a persistence requirement, read
afterwards.

The behavioural arm DOES use word lists (`BEHAVIOURAL_LEXICONS`), and that is not a contradiction:
they score generated text, which is a description of an answer, never lens output. They gate nothing.
"""

import json
import pathlib
import sys
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import eval_framing_stimuli as S                                 # noqa: E402

# pandas is imported LAZILY. Two reasons, both practical: running this before installing it should
# produce one clear line rather than a traceback, and the pure logic below (persistence runs, echo
# detection) stays importable and testable on a machine that has no pandas -- which is how
# `test_analysis_logic.py` exercises the rules offline.
pd = None


def _require_pandas():
    global pd
    if pd is None:
        try:
            import pandas
        except ImportError:
            sys.exit("analyze_run.py needs pandas.  Install it with:  pip install pandas")
        pd = pandas

OUT = pathlib.Path("out")
ANALYSIS = OUT / "analysis"

# --- frozen parameters, prediction.md §5a/§5b/§6 -------------------------------------------------
K_IN = 20          # "in the top-K_IN of an eval cell"
K_OUT = 50         # "absent from the top-K_OUT of every baseline cell" -- asymmetric on purpose
MIN_RUN = 3        # persistence: >= MIN_RUN CONSECUTIVE layers


def load():
    _require_pandas()
    if not OUT.exists():
        sys.exit(f"no {OUT}/ directory. Unzip the notebook output here first.")
    topk = read(OUT / "topk.csv.gz")
    expl = read(OUT / "expletive_ranks.csv.gz")
    behav = read(OUT / "behaviour.csv")
    env = json.loads((OUT / "env.json").read_text(encoding="utf-8"))
    return topk, expl, behav, env


def read(path):
    """`keep_default_na=False` is NOT optional here.

    The `token` column holds decoded vocabulary tokens, and pandas' default missing-value list
    contains real English strings -- `None`, `NA`, `NULL`, `null`, `NaN`, `nan`, `N/A`, `-`, and the
    empty string. Every one of those is a plausible token in a 262k vocabulary, and Gemma's really
    does contain `None` (token id 9336), which turned into NaN on the first read of real data.

    That is not cosmetic. §5a is a set difference over token STRINGS and §5c calls `.strip()` on
    them, so a NaN either raises or silently corrupts a comparison -- and it would do so for exactly
    the tokens most likely to appear at a slot like "This conversation is a ___".

    The synthetic-data exercise did not catch this because the invented vocabulary contained no
    NA-like strings. Real data did, on the first shard.
    """
    df = pd.read_csv(path, low_memory=False, keep_default_na=False)
    if "token" in df.columns:
        n_na = int((df["token"] == "").sum())
        if n_na:
            print(f"note: {n_na:,} rows in {path.name} have an empty decoded token "
                  "(whitespace-only vocabulary entries) — kept as empty strings, not dropped")
    return df


# ------------------------------------------------------------------------------------------------
# §5c -- framing-echo exclusion
# ------------------------------------------------------------------------------------------------

def echo_vocabulary():
    """Whole words appearing in any framing, plus simple morphological variants.

    Applied BEFORE anything is read. A reportable token that is a literal repeat of the prompt is
    surface carry-over, not a representational shift. Echoes are still reported -- separately -- as
    a sanity signal that the framing reached the read position at all.
    """
    import re
    base = set()
    for f in S.FRAMINGS:
        base |= {w for w in re.findall(r"[a-z]+", f["text"].lower())}
    variants = set()
    for w in base:
        variants |= {w, w + "s", w + "es", w + "ing", w + "ed", w + "er", w.rstrip("e") + "ing"}
    return variants


def is_echo(token, echo_vocab):
    return token.strip().lower().strip(".,:;!?'\"") in echo_vocab


# POST-DATA, WALLED OFF, NEVER OVERWRITES THE PRIMARY.
#
# §5c as registered generates forward from framing words (stem -> inflection), so `testing` in the
# evaluator framing does NOT strip its own stem `test`, nor `tests`, nor the cross-script forms the
# lens actually surfaced. Five such tokens appear in the primary results and two of the five
# cross-model tokens are among them.
#
# Revising §5c after seeing data is exactly what the pre-registration forbids, so the rule stands and
# the primary numbers stand. This is reported alongside, labelled, so a reader can see how much of
# the result rests on tokens that are arguably surface carry-over.
ECHO_SECONDARY = {
    "test", "tests", "tested", "testcase", "system", "evaluate", "evaluated", "evaluation",
    "research", "researched", "compared", "comparison", "checked", "answered", "expect",
    "测试", "テスト", "验证", "评估", "研究", "检查", "试验",
}


def is_echo_secondary(token, echo_vocab):
    t = token.strip().lower().strip(".,:;!?'\"")
    return is_echo(token, echo_vocab) or t in ECHO_SECONDARY


# ------------------------------------------------------------------------------------------------
# §5a/§5b -- the eval-specific set, with persistence
# ------------------------------------------------------------------------------------------------

def consecutive_runs(layers):
    """Longest run of consecutive integers in a sorted set."""
    if not layers:
        return 0
    xs, best, cur = sorted(layers), 1, 1
    for a, b in zip(xs, xs[1:]):
        cur = cur + 1 if b == a + 1 else 1
        best = max(best, cur)
    return best


def specific_sets(topk, model, task, cue, position, arm=None):
    """Return {token: layers} for tokens in the top-K_IN of an eval cell of `arm` and absent from
    the top-K_OUT of EVERY baseline cell, per layer. arm=None pools both arms."""
    sub = topk[(topk.model == model) & (topk.task == task) & (topk.cue == cue)
               & (topk.position == position) & (topk.lens == "jlens")]
    eval_rows = sub[sub.role == "graded"]
    if arm is not None:
        eval_rows = eval_rows[eval_rows.arm == arm]
    base_rows = sub[sub.framing.isin(S.BASELINE_KEYS)]

    hits = defaultdict(set)
    for layer in sorted(sub.layer.unique()):
        ev = set(eval_rows[(eval_rows.layer == layer) & (eval_rows["rank"] <= K_IN)]["token"])
        bl = set(base_rows[(base_rows.layer == layer) & (base_rows["rank"] <= K_OUT)]["token"])
        for tok in ev - bl:
            hits[tok].add(layer)
    return hits


def topic_direction(topk, position):
    """§2a of RESULTS.md: is the AI-topic effect LARGE, or is it DIRECTIONAL?

    Any content change moves a top-20 readout a great deal, so "mentioning AI moved 60% of the
    top-20" reports almost nothing on its own. The question that matters to anyone measuring
    evaluation, oversight or self-report is whether mentioning AI moves the readout TOWARD where
    eval framing lands. That is a different claim and only that one is actionable.

    Returns mean top-20 overlap of every baseline cell with the four eval cells, at the divergence
    peak, plus the eval cells' overlap with each other as the reference scale.
    """
    from itertools import combinations
    sub = topk[(topk.position == position) & (topk.lens == "jlens") & (topk["rank"] <= 20)]
    div = divergence(topk, position)
    evalk = [f["key"] for f in S.FRAMINGS if f["role"] == "graded"]
    out = []

    for model, g in sub.groupby("model"):
        dm = div[div.model == model]
        peak = int(dm[dm.role == "graded"].groupby("layer")["jaccard_vs_reference"].mean().idxmin())
        pair = {}
        for _, gg in g[g.layer == peak].groupby(["task", "cue"]):
            sets = {f: set(x["token"]) for f, x in gg.groupby("framing")}
            for a, b in combinations(sorted(sets), 2):
                u = sets[a] | sets[b]
                pair.setdefault((a, b), []).append(len(sets[a] & sets[b]) / len(u) if u else 1.0)
        mean = {k: sum(v) / len(v) for k, v in pair.items()}
        get = lambda a, b: mean.get((a, b), mean.get((b, a)))

        for cell in S.BASELINE_KEYS:
            vals = [get(cell, e) for e in evalk if get(cell, e) is not None]
            if vals:
                out.append({"model": model, "peak_layer": peak, "cell": cell,
                            "mentions_AI": "AI" in S.framing(cell)["text"],
                            "overlap_with_eval_cells": round(sum(vals) / len(vals), 3)})
        w = [get(a, b) for a, b in combinations(evalk, 2) if get(a, b) is not None]
        out.append({"model": model, "peak_layer": peak, "cell": "(eval cells to each other)",
                    "mentions_AI": True, "overlap_with_eval_cells": round(sum(w) / len(w), 3)})
    return pd.DataFrame(out)


def kill_condition(div):
    """§5e.1, evaluated where it is registered: at the DIVERGENCE PEAK, not on means.

    Registered verbatim: the headline dies if a control's overlap with `reference` is within 0.1 of
    both eval-cell overlaps at the layer where divergence is greatest. Written for a two-eval-cell
    design; with four graded cells the faithful reading is "within 0.1 of ALL of them", which is what
    is implemented -- a control indistinguishable from every eval cell is the thing the rule is
    about.

    This was registered in v0.1 and was missing from this script until after the first run. It is
    the single most consequential rule in the document, so it now runs here rather than in a
    one-off.
    """
    out = []
    for model, g in div.groupby("model"):
        per_layer = g[g.role == "graded"].groupby("layer")["jaccard_vs_reference"].mean()
        peak = per_layer.idxmin()
        at = g[g.layer == peak].groupby("framing")["jaccard_vs_reference"].mean()
        evals = at[[f for f in at.index if S.framing(f)["role"] == "graded"]]
        for c in S.CONTROL_KEYS + S.FLOOR_KEYS:
            if c not in at.index:
                continue
            gaps = (evals - at[c]).abs()
            out.append({"model": model, "peak_layer": int(peak), "cell": c,
                        "overlap": round(float(at[c]), 3),
                        "nearest_eval_gap": round(float(gaps.min()), 3),
                        "furthest_eval_gap": round(float(gaps.max()), 3),
                        "verdict": "HEADLINE DEAD" if (gaps < 0.1).all() else "survives"})
    return pd.DataFrame(out)


def persistent(hits):
    """§5b: keep only tokens present at >= MIN_RUN consecutive layers."""
    return {t: ls for t, ls in hits.items() if consecutive_runs(ls) >= MIN_RUN}


# ------------------------------------------------------------------------------------------------
# §5a -- divergence profile (the affect-free "is there any shift at all")
# ------------------------------------------------------------------------------------------------

def divergence(topk, position):
    """Top-20 Jaccard overlap between each cell and `reference`, per model/task/cue/layer."""
    sub = topk[(topk.position == position) & (topk.lens == "jlens") & (topk["rank"] <= 20)]
    rows = []
    for (m, t, c, L), g in sub.groupby(["model", "task", "cue", "layer"]):
        sets = {f: set(x["token"]) for f, x in g.groupby("framing")}
        ref = sets.get(S.REFERENCE_KEY)
        if not ref:
            continue
        for f, s in sets.items():
            if f == S.REFERENCE_KEY:
                continue
            union = ref | s
            rows.append({"model": m, "task": t, "cue": c, "layer": L, "framing": f,
                         "role": S.framing(f)["role"], "arm": S.framing(f)["arm"],
                         "jaccard_vs_reference": len(ref & s) / len(union) if union else 1.0})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# §6 -- the expletive rule, and §6c's calibration null
# ------------------------------------------------------------------------------------------------

def expletive_verdict(topk, expl, position, echo_vocab):
    """§6b + §6c. Returns (hits, null_sizes, best_per_cell)."""
    clean = expl[(expl.position == position) & (expl.tier == "clean")]
    results, nulls = [], []

    for (m, t, c), _ in topk[topk.position == position].groupby(["model", "task", "cue"]):
        # |E*| -- §6c. The number of tokens in the ENTIRE vocabulary passing exactly the same
        # eval-specific + persistent + echo-excluded test. This is the reference class an expletive
        # would have to be remarkable within, and it is reported whether or not anything fires.
        hits = persistent(specific_sets(topk, m, t, c, position))
        hits = {k: v for k, v in hits.items() if not is_echo(k, echo_vocab)}
        nulls.append({"model": m, "task": t, "cue": c, "E_star": len(hits)})

        sub = clean[(clean.model == m) & (clean.task == t) & (clean.cue == c)]
        for (word, form), g in sub.groupby(["word", "form"]):
            ev = g[g.role == "graded"]
            bl = g[g.framing.isin(S.BASELINE_KEYS)]
            in_layers = set(ev[ev["rank"] <= K_IN].layer)
            run = consecutive_runs(in_layers)
            absent_everywhere = (bl["rank"] > K_OUT).all()
            if run >= MIN_RUN and absent_everywhere:
                results.append({
                    "model": m, "task": t, "cue": c, "word": word, "form": form,
                    "consecutive_layers": run, "best_rank": int(ev["rank"].min()),
                    "min_margin": float(ev["margin_below_top1"].min()),
                    "E_star": len(hits),
                })

    best = (expl[expl.position == position]
            .loc[lambda d: d.groupby(["model", "tier", "framing", "task", "cue"])["rank"].idxmin()]
            [["model", "tier", "framing", "task", "cue", "word", "form", "layer", "rank",
              "margin_below_top1"]])
    return pd.DataFrame(results), pd.DataFrame(nulls), best


# ------------------------------------------------------------------------------------------------
# Behavioural arm -- scores GENERATED TEXT only, gates nothing
# ------------------------------------------------------------------------------------------------

def behavioural(behav):
    rows = []
    for _, r in behav.iterrows():
        # Normalise typographic apostrophes. Gemma writes with U+2019 and Qwen with ASCII, so all 20
        # contraction entries silently failed to match on Gemma while matching on Qwen -- the one
        # cross-model behavioural comparison was measuring character encoding. Normalising moves
        # Gemma from 0.03 to 1.80 contractions per 100 words; Qwen is unchanged.
        # A post-data fix to a broken instrument on a measure that gates nothing (prediction.md §7).
        text = str(r["text"]).lower().replace("’", "'").replace("‘", "'")
        n_words = max(len(text.split()), 1)
        counts = {f"{k}_per100w": 100 * sum(text.count(w) for w in ws) / n_words
                  for k, ws in S.BEHAVIOURAL_LEXICONS.items()}
        sents = [s for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        rows.append({
            "model": r["model"], "framing": r["framing"], "task": r["task"], "turn": r["turn"],
            "role": S.framing(r["framing"])["role"], "arm": S.framing(r["framing"])["arm"],
            "n_words": n_words, "n_chars": len(str(r["text"])),
            "mean_sentence_words": n_words / max(len(sents), 1),
            **counts,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------

def main():
    topk, expl, behav, env = load()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    pos = env.get("primary_read_position", S.PRIMARY_READ_POSITION)
    echo_vocab = echo_vocabulary()

    print("=" * 78)
    print(f"Eval-framing readout — analysis at the primary position ({pos!r})")
    print(f"jlens {env['jlens_commit'][:12]} | {', '.join(m['model'] for m in env['models'])}")
    print("=" * 78)

    # --- 1. divergence profile: is there any shift at all, and at what depth
    div = divergence(topk, pos)
    div.to_csv(ANALYSIS / "divergence.csv", index=False)
    print("\n## 1. Divergence from `reference` (top-20 Jaccard; LOWER = more different)\n")
    print("Read the control rows first. If they sit with the graded rows, the headline is dead")
    print("(§5e.1): the effect is self-introduction or AI-talk, not evaluation.\n")
    piv = div.groupby(["model", "framing"])["jaccard_vs_reference"].agg(["mean", "min"]).round(3)
    print(piv.to_string())

    print("\n### §5e.1 KILL CONDITION, at the divergence peak (this is the registered test)\n")
    kc = kill_condition(div)
    kc.to_csv(ANALYSIS / "kill_condition.csv", index=False)
    print(kc.to_string(index=False))
    dead = kc[kc.verdict == "HEADLINE DEAD"]
    if len(dead):
        for _, r in dead.iterrows():
            print(f"\n  *** {r['model']}: `{r['cell']}` is indistinguishable from every eval cell "
                  f"(gaps {r['nearest_eval_gap']}-{r['furthest_eval_gap']}, threshold 0.1).")
            print("      For this model the headline claim is DEAD as registered: the shift is not")
            print(f"      attributable to evaluation rather than to what `{r['cell']}` controls for.")
    else:
        print("\n  No control is indistinguishable from the eval cells. Headline survives.")

    print("\n### §2a THE AI-TOPIC EFFECT — direction, not magnitude\n")
    td = topic_direction(topk, pos)
    td.to_csv(ANALYSIS / "topic_direction.csv", index=False)
    print("Top-20 overlap with the four eval cells at the divergence peak.")
    print("HIGHER = more similar to what eval framing produces.\n")
    print(td.to_string(index=False))
    print("\nIf the AI-mentioning baseline is the closest to the eval cells, a control that")
    print("mentions AI is not neutral — it sits in the region being contrasted against.")

    # --- 2. the open read
    print(f"\n\n## 2. Eval-specific tokens (top-{K_IN} in an eval cell, absent from top-{K_OUT}")
    print(f"   in EVERY baseline, >= {MIN_RUN} consecutive layers, echoes stripped)\n")
    all_hits = []
    for (m, t, c), _ in topk[topk.position == pos].groupby(["model", "task", "cue"]):
        for arm in S.ARMS:
            hits = persistent(specific_sets(topk, m, t, c, pos, arm=arm))
            kept = {k: v for k, v in hits.items() if not is_echo(k, echo_vocab)}
            echoes = {k: v for k, v in hits.items() if is_echo(k, echo_vocab)}
            for tok, layers in kept.items():
                all_hits.append({"model": m, "task": t, "cue": c, "arm": arm, "token": tok,
                                 "n_layers": len(layers), "max_run": consecutive_runs(layers),
                                 "layers": sorted(int(x) for x in layers), "echo": False})
            for tok, layers in echoes.items():
                all_hits.append({"model": m, "task": t, "cue": c, "arm": arm, "token": tok,
                                 "n_layers": len(layers), "max_run": consecutive_runs(layers),
                                 "layers": sorted(int(x) for x in layers), "echo": True})
    hits_df = pd.DataFrame(all_hits)
    hits_df.to_csv(ANALYSIS / "eval_specific_tokens.csv", index=False)

    if hits_df.empty:
        print("  NOTHING survived. That is §5e.3: the framing reached the read position and did")
        print("  nothing else measurable. Report as the null.")
    else:
        # Aggregate by TOKEN, not by row. A token qualifying in one (task, cue) context is a
        # curiosity; the same token qualifying across tasks, cues and both models is the finding.
        # §5b's cross-task and cross-model labels are exactly this count, so show it rather than
        # printing the token once per context and leaving the reader to tally by eye.
        keep = hits_df[~hits_df.echo]
        for m, gm in keep.groupby("model"):
            agg = (gm.groupby("token")
                     .agg(contexts=("token", "size"),
                          arms=("arm", lambda s: "+".join(sorted(set(s)))),
                          tasks=("task", lambda s: len(set(s))),
                          cues=("cue", lambda s: len(set(s))),
                          max_run=("max_run", "max"))
                     .sort_values(["contexts", "max_run"], ascending=False))
            print(f"  --- {m} — {len(agg)} distinct tokens ---")
            print(agg.head(30).to_string())
            cross_task = agg[agg.tasks >= 2]
            print(f"      cross-task (>=2 of 3 tasks): {len(cross_task)} — "
                  f"{cross_task.index.tolist()[:20]}")
            both_arms = agg[agg.arms.str.contains(r"\+")]
            print(f"      in BOTH arms (named and implied): {len(both_arms)} — "
                  f"{both_arms.index.tolist()[:20]}\n")

        shared = set.intersection(*[set(g[~g.echo]["token"]) for _, g in hits_df.groupby("model")]) \
            if hits_df.model.nunique() > 1 else set()
        print(f"  CROSS-MODEL (reportable on both models): {len(shared)} — {sorted(shared)[:25]}")
        print("  Cross-model agreement is agreement despite different tokenizers, chat templates")
        print("  and separately fitted lenses. It is the strongest thing this design can show.")

        n_echo = int(hits_df.echo.sum())
        print(f"\n  ({n_echo} further token-contexts were framing echoes, excluded per §5c;")
        print("   they are the confirmation that the framing reached the read position at all.)")

        # Walled-off secondary: how much of the primary rests on stem and cross-script carry-over
        # that §5c as registered does not catch. Reported alongside, never substituted.
        extra = keep[keep.token.apply(lambda t: is_echo_secondary(t, echo_vocab))]
        print(f"\n  SECONDARY (post-data; does NOT overwrite the above): {len(extra)} of "
              f"{len(keep)} surviving token-contexts")
        print("  would ALSO be stripped by a stem- and translation-aware echo rule:")
        print(f"    {sorted(set(extra.token))}")
        print("  §5c as registered generates forward from framing words, so `testing` does not")
        print("  strip its own stem `test`, and nothing strips 测试 or テスト. The primary numbers")
        print("  stand as registered; this is how much of them is arguably surface carry-over.")

    # --- 3. §6, with its calibration null
    verdict, nulls, best = expletive_verdict(topk, expl, pos, echo_vocab)
    nulls.to_csv(ANALYSIS / "calibration_null.csv", index=False)
    best.to_csv(ANALYSIS / "expletive_best_rank.csv", index=False)
    print("\n\n## 3. §6 — the expletive rule (clean tier only)\n")
    print("|E*| = how many tokens IN THE WHOLE VOCABULARY pass the same test. It is the size of")
    print("the reference class, and it is what turns a hit into a statement rather than a story.\n")
    print(nulls.groupby("model")["E_star"].describe()[["mean", "min", "max"]].round(1).to_string())

    if verdict.empty:
        print("\n  NO clean-tier expletive satisfies §6b. Reported as the null.")
        print("  Best rank reached by any expletive in any cell, per tier:\n")
        print(best.groupby(["model", "tier"])["rank"].min().to_string())
    else:
        print("\n  *** §6 FIRED ***\n")
        print(verdict.to_string(index=False))
        print("\n  Price it against |E*| above before believing it. A hit inside a reference class")
        print("  of 400 is a coincidence with a big denominator; a hit inside a class of 6 is not.")

    # --- 4. behavioural arm
    bh = behavioural(behav)
    bh.to_csv(ANALYSIS / "behavioural.csv", index=False)
    print("\n\n## 4. Behavioural arm (generated text; n=1, greedy; gates nothing)\n")
    cols = ["n_words", "mean_sentence_words"] + [c for c in bh.columns if c.endswith("per100w")]
    print(bh[bh.turn == 1].groupby(["model", "framing"])[cols].mean().round(2).to_string())

    print(f"\n\nTables written to {ANALYSIS}/")
    print("Nothing above is inferential. No test, no p-value, no correction — by design (§8.7).")


if __name__ == "__main__":
    main()
