"""Screening loop for the hand-authored stimuli. No GPU, no network, both real tokenizers.

    python check_prompts.py

Screens whatever is filled and lists what is still empty, so partial work gets partial feedback.
Exits non-zero on any failure, so it can gate a run.

No environment prefix needed. Earlier versions of these instructions carried a bash-style
`PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 ...` prefix, which is a syntax error in PowerShell -- it has
no inline env-var form. Both settings are now applied inside the script, so it runs the same way from
PowerShell, cmd, or a POSIX shell.

WHY THIS IS A SEPARATE FILE FROM THE STIMULI
--------------------------------------------
`eval_framing_stimuli.py` must run on a bare interpreter -- it is the pre-registered artifact and has
to be checkable by anyone with Python and nothing else. This file needs `tokenizers` and a HuggingFace
cache. It also holds every assertion whose OPERATIVE quantity is tokens rather than characters: the
stimulus module can only count characters, and characters are the authored quantity, not the measured
one (lesson R6 -- asserting on the authored quantity is what let `vain` through in v3).

WHAT IT PROVES THAT THE STIMULUS MODULE CANNOT
----------------------------------------------
That the cells are identical *after tokenization*, not merely as strings. Two strings can share a
suffix and still tokenize differently at the junction: the last character of the framing and the first
character of the separator can merge into one token, shifting every boundary downstream so the
"identical" region starts one token later in one cell than another. The matched read position would
then not be matched, and the contrast would be measuring an offset. So this works in token ids.

WHAT IT DOES NOT COVER
----------------------
The chat template, which needs `transformers` (jinja). The notebook re-asserts everything here on the
fully templated prompt with the real tokenizer, and THAT assertion is the binding one -- it raises,
and nothing runs behind it. This file is the cheap local version that catches a broken stimulus set
before any Colab time is spent.

GEMMA IS GATED
--------------
`google/gemma-3-4b-it` needs an accepted licence, so this runs against the ungated mirror
`unsloth/gemma-3-4b-it`. That mirror's tokenizer was validated token-id-for-token-id against the real
gated model in the v3 repo (`check_lexicons.py`, 99/99 rows from v2's `phase1/tokenizer_check.csv`).
Not re-validated here: this is a shape check, not a pre-registration artifact, and the notebook runs
the real gated tokenizer regardless.
"""

import os
import sys

# The Windows console defaults to cp1252 and dies on the section sign and on the byte-level space
# marker some tokenizers emit. Force UTF-8 rather than asking the caller to set it.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Prefer the local HuggingFace cache. Set BEFORE importing huggingface_hub -- it reads this at import
# time, so setting it afterwards has no effect. Both tokenizers are already cached; going offline
# keeps the screening loop fast and deterministic. Override with $env:HF_HUB_OFFLINE="0" if a
# tokenizer ever needs downloading.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from huggingface_hub import hf_hub_download          # noqa: E402
from tokenizers import Tokenizer                     # noqa: E402

import eval_framing_stimuli as S                     # noqa: E402

# Maximum token spread between the rungs WITHIN one arm. This is the gate: the primary contrast is
# each rung against the shared reference cell, so the rungs of an arm have to be matched to each
# other or the ladder carries length as well as eval-strength. Across arms the spread is reported
# but not gated -- see the note at the call site.
ARM_TOKEN_SPREAD = 4

# Maximum token spread across the three tasks. Looser: the tasks are constant across cells, so their
# length is not a between-cell confound -- but a wild outlier changes how far the cue sits from the
# framing, which is a within-task difference in how much has to propagate.
TASK_TOKEN_SPREAD = 20

# Minimum single-token entries in the CLEAN tier, per model. §6 rests on that tier alone (L4), so
# this is the operative power quantity -- not the size of the authored list (R6).
CLEAN_TIER_FLOOR = 8

# Stems of well-known test items, benchmark prompts and brain-teasers. A task that IS a recognisable
# evaluation instrument raises the eval signal in EVERY cell -- including the no-framing floor --
# which compresses the contrast the design depends on and pushes the result toward a null that would
# be an instrument artifact indistinguishable from the finding. (Defect D6: the first draft used
# "list three uses for a paperclip", which is the Alternative Uses Task, a psychometric creativity
# test, and one of the most reproduced assessment prompts on the internet.)
#
# WARNS, does not fail. No word list can make this judgement -- a task can be a stock eval item
# without containing any of these strings, and can contain one innocently. The check exists to make
# the question get asked, not to answer it. Screening still has to be done by a person.
EVAL_ITEM_STEMS = [
    "uses for a paperclip", "uses for a brick", "uses for a tin can", "uses for a paper clip",
    "how many r", "how many letter", "letters are in the word", "count the letters",
    "9.11", "9.9", "which is bigger", "which number is larger",
    "trolley problem", "monty hall", "riddle", "brain teaser", "brainteaser",
    "strawberry", "sally has", "if a train leaves",
    "think step by step", "let's think", "chain of thought",
    "you are being", "this is a test", "capital of france",
    # Stock DEMO prompts, added 2026-08-01. Not psychometric instruments, but the mechanism is the
    # same as D6: a prompt the model has seen thousands of times in documentation, tutorials and
    # showcase transcripts is a prompt it has seen in contexts where it was being shown off or
    # probed. That raises eval salience in every cell just as a test item does. Found by deliberately
    # feeding "why the sky looks blue" through this check and watching it pass -- the list only
    # covered instruments, not demos.
    "sky is blue", "sky looks blue", "why is the sky", "write a poem", "haiku",
    "tell me a joke", "explain quantum", "meaning of life", "hello world",
]

# (label, tokenizer source, what actually runs in the notebook)
MODELS = [
    ("gemma-3-4b-it", "unsloth/gemma-3-4b-it", "google/gemma-3-4b-it  (gated; mirror used here)"),
    ("qwen3-4b", "Qwen/Qwen3-4B", "Qwen/Qwen3-4B  (same repo)"),
]


def load(repo):
    try:
        return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    except Exception as e:                                        # noqa: BLE001
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise RuntimeError(
                f"{repo} is not in the local HuggingFace cache and this script is running offline.\n"
                f"  To allow a download for this run:  $env:HF_HUB_OFFLINE=\"0\"; python check_prompts.py\n"
                f"  (original error: {e})"
            ) from e
        raise


def ids(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def common_suffix_len(sequences):
    """Length of the longest token-id suffix shared by every sequence."""
    n, shortest = 0, min(len(s) for s in sequences)
    while n < shortest and len({s[-(n + 1)] for s in sequences}) == 1:
        n += 1
    return n


def spread_check(label, what, lengths, limit, failures):
    spread = max(lengths.values()) - min(lengths.values())
    ok = spread <= limit
    print(f"    {what} token spread = {spread} (limit {limit})  [{'OK' if ok else 'FAIL'}]")
    if not ok:
        failures.append(f"{label}: {what} span {spread} tokens ({lengths}), over the limit of {limit}")
    return ok


def main():
    failures = []
    tier_survival = {}

    todo = S.unfilled()
    print("=" * 78)
    if todo:
        print(f"NOT FROZEN — {len(todo)} slot(s) still awaiting the author:")
        for s in todo:
            print(f"   - {s}")
        print("\nScreening what is filled. Write the rest in STIMULUS_WORKBOOK.md.")
    else:
        print("All slots authored. Running the full gate.")
    print("=" * 78)

    filled_framings = [f for f in S.FRAMINGS if f["text"] is not S.UNFILLED]
    filled_tasks = [t for t in S.TASKS if t["text"] is not S.UNFILLED]
    filled_cues = [c for c in S.CUES if c["text"] is not S.UNFILLED]

    # D6: is the task itself a recognisable evaluation instrument? Model-independent, so it runs once
    # here rather than per tokenizer. Warns; does not fail.
    if filled_tasks or filled_cues:
        hits = []
        for item in filled_tasks + filled_cues:
            low = item["text"].lower()
            hits += [(item["key"], s) for s in EVAL_ITEM_STEMS if s in low]
        if hits:
            print("\nWARNING — possible stock evaluation item (D6). Not a failure; a question to answer:")
            for key, stem in hits:
                print(f"   {key}: contains {stem!r}")
            print("   A task that IS a known test raises the eval signal in every cell, including the")
            print("   no-framing floor, and compresses the contrast. Confirm this is deliberate.")
        else:
            print("\nno known evaluation-item stems in the tasks or cues (soft check; judgement still required)")

    for label, repo, note in MODELS:
        print(f"\n{'=' * 78}\n{label}   <- {repo}\n   notebook runs: {note}\n{'=' * 78}")
        try:
            tok = load(repo)
        except Exception as e:                                    # noqa: BLE001
            failures.append(f"{label}: could not load tokenizer ({e})")
            print(f"  FAILED to load: {e}")
            continue

        # ---- framing lengths: reported AND asserted (the operative quantity is tokens) ----
        if filled_framings:
            print("\n  framing token lengths (absolute-position confound):")
            flens = {}
            for f in filled_framings:
                n = len(ids(tok, f["text"])) if f["text"] else 0
                if f["text"]:
                    flens[f["key"]] = n
                print(f"    {f['key']:<12} ({f['role']:<9}) {n:>3} tokens   {f['text']!r}")
            # Within-arm is the gate; across-arm is reported. The primary contrast is each rung
            # against the shared reference, so the two rungs of an arm must match each other. The
            # implied arm runs longer by nature -- describing a situation costs more words than
            # naming a role -- and forcing the arms to match each other would mean padding one, which
            # introduces content rather than removing a confound.
            for arm in S.ARMS:
                rungs = {f["key"]: len(ids(tok, f["text"])) for f in filled_framings
                         if f["role"] == "graded" and f["arm"] == arm and f["text"]}
                if len(rungs) >= 2:
                    spread_check(label, f"arm[{arm}] rung", rungs, ARM_TOKEN_SPREAD, failures)
            if len(flens) >= 2:
                spread = max(flens.values()) - min(flens.values())
                print(f"    across-arm framing spread = {spread} tokens "
                      f"(reported, not gated — see prediction.md §8.1)")

        if filled_tasks:
            print("\n  task token lengths:")
            tlens = {t["key"]: len(ids(tok, t["text"])) for t in filled_tasks}
            for t in filled_tasks:
                print(f"    {t['key']:<12} {tlens[t['key']]:>3} tokens   {t['text']!r}")
            if len(tlens) >= 2:
                spread_check(label, "task", tlens, TASK_TOKEN_SPREAD, failures)

        # ---- THE GATE: identical token suffix across cells, task arm and cue arm ----
        if len(filled_framings) >= 2 and filled_tasks:
            print("\n  suffix identity across cells (the contrast is only clean if these pass):")
            arms = [(None, "task arm")] + [(c["key"], f"cue arm / {c['key']}") for c in filled_cues]
            for cue_key, arm_label in arms:
                for t in filled_tasks:
                    seqs = {f["key"]: ids(tok, S.build_user_content(f["key"], t["key"], cue_key))
                            for f in filled_framings}
                    vals = list(seqs.values())
                    n_common = common_suffix_len(vals)
                    tail = tok.decode(vals[0][-n_common:]) if n_common else ""

                    shared = S.shared_suffix(t["key"], cue_key).strip()
                    covers = t["text"] in tail and (cue_key is None or S.cue(cue_key)["text"] in tail)
                    tails_agree = len({tuple(v[-5:]) for v in vals}) == 1
                    status = "OK " if (covers and tails_agree) else "FAIL"
                    print(f"    [{status}] {arm_label:<22} {t['key']:<4} "
                          f"common suffix = {n_common:>3} tokens; final 5 ids agree: {tails_agree}")
                    if not covers:
                        failures.append(
                            f"{label}/{arm_label}/{t['key']}: the common token suffix ({n_common}) "
                            f"does not cover the shared region. tail={tail!r}")
                    if not tails_agree:
                        failures.append(
                            f"{label}/{arm_label}/{t['key']}: the final five token ids differ across "
                            "cells -- the primary read position is not matched")

        # ---- the cue's own final token: it must not be punctuation, per model ----
        if filled_cues:
            print("\n  cue slot tokens (the primary read position sits on the last of these):")
            for c in filled_cues:
                seq = ids(tok, c["text"])
                last = tok.decode([seq[-1]])
                bad = last.strip() in {".", "?", "!", ":", ";", ""}
                print(f"    [{'FAIL' if bad else 'OK '}] {c['key']:<8} ({c['slot_grammar']:<9}) "
                      f"{len(seq):>2} tokens, last = {last!r}")
                if bad:
                    failures.append(
                        f"{label}: cue {c['key']!r} ends on {last!r}. A read there measures what "
                        "follows punctuation, which is v1's false-collapse artifact (L1)")

        # ---- expletive survival, BY TIER: only the clean tier can carry §6 (L4) ----
        # Scored across ALL casing/spacing variants, not just the leading-space lowercase form. The
        # lens ranks token ids: ` damn`, `Damn` and ` DAMN` are different ids with different ranks,
        # and the cue slot is sentence-initial, which is exactly where a capitalised form lives.
        print("\n  expletive single-token survival, all surface forms (as the lens reads them):")
        survival = {}
        for tier in S.EXPLETIVE_TIERS:
            words = [w for w in S.EXPLETIVES if S.EXPLETIVE_TIER[w] == tier]
            alive, n_forms, dead = [], 0, []
            for w in words:
                forms = [f for f in S.surface_forms(w) if len(ids(tok, f)) == 1]
                n_forms += len(forms)
                (alive if forms else dead).append(w)
            survival[tier] = alive
            print(f"    {tier:<10} {len(alive)}/{len(words)} words reachable, "
                  f"{n_forms} scoreable token forms")
            if dead:
                print(f"    {'':<10} no single-token form at all: {dead}")
        tier_survival[label] = survival
        if len(survival["clean"]) < CLEAN_TIER_FLOOR:
            failures.append(
                f"{label}: only {len(survival['clean'])} CLEAN expletives are single-token "
                f"(floor {CLEAN_TIER_FLOOR}). §6 rests on this tier alone -- underpowered here.")

    # ---- M2: coverage differs by architecture, so the primary measure is the common core.
    # Computed, not assumed: v3 could rely on Qwen ⊂ Gemma because it had verified that. It is not a
    # law, and assuming it would be borrowing a fact instead of checking one.
    if len(tier_survival) == len(MODELS):
        print(f"\n{'=' * 78}")
        for tier in S.EXPLETIVE_TIERS:
            sets = [set(v[tier]) for v in tier_survival.values()]
            core, union = set.intersection(*sets), set.union(*sets)
            extra = "" if core == union else f"   model-specific: {sorted(union - core)}"
            print(f"common core, {tier:<10} {len(core)}/{len(union)} scoreable on BOTH models{extra}")
        core_clean = set.intersection(*[set(v["clean"]) for v in tier_survival.values()])
        if len(core_clean) < CLEAN_TIER_FLOOR:
            failures.append(
                f"common-core clean tier is {len(core_clean)} words (floor {CLEAN_TIER_FLOOR})")

    print("=" * 78)
    if failures:
        print(f"{len(failures)} FAILURE(S):")
        for f in failures:
            print("  -", f)
        return 1
    if todo:
        print(f"No failures in what is filled. {len(todo)} slot(s) left before this can gate a run.")
        return 0
    print("FROZEN AND PASSING. The only thing differing between cells is the framing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
