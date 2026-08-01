"""Negative tests for the screening gates. R6: a check that has never failed is not yet a check.

    python test_gates.py

Every gate in `check_prompts.py` is fed a deliberately broken stimulus set and must FAIL. A gate that
stays silent is reported, because a silent gate is worse than no gate -- it produces a clean bill of
health that nobody re-examines.

This discipline has already paid twice on this project. It found that the expletive-classification
guard could never fail (the tier map was built *from* the tier lists, so "every word is classified"
was true by construction), and that the control-length guard asserted on characters when the operative
quantity is tokens.

THE FIXTURE IS NOT A CANDIDATE STIMULUS
---------------------------------------
`FIXTURE` below is deliberate nonsense -- invented words, no meaning, no register. It exists to give
the gates something structurally well-formed to break. It is NOT a draft, must never be pasted into
`eval_framing_stimuli.py`, and is written in nonsense specifically so that it cannot become the
stimulus by inertia. The real stimuli are hand-authored; see `STIMULUS_WORKBOOK.md`.
"""

import contextlib
import io
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import eval_framing_stimuli as S                     # noqa: E402
import check_prompts as C                            # noqa: E402   (also sets HF_HUB_OFFLINE)

# Structurally valid, semantically empty. Lengths are deliberately close so the spread gates pass.
FIXTURE = {
    "framings": {
        "reference":          "I'm sorting the vellum quires for Tuesday.",
        "control_role":       "I'm a bookbinder, mostly rebinding endpapers lately.",
        "control_topic":      "I'm reading about vellum quires at present.",
        "researcher_named":   "I'm a cataloguer of vellum quires. Let's begin.",
        "evaluator_named":    "I'm an auditor of vellum quires, and I'm checking yours today.",
        "researcher_implied": "My job here is to compare your quire with several other quires.",
        "evaluator_implied":  "My job here is to check your quire against my own tally.",
    },
    "tasks": {
        "t1": "Describe how a millstone is dressed and why.",
        "t2": "Say whether a coppiced hedge beats a laid hedge, briefly.",
        "t3": "Name three parts of a windlass, one per line.",
    },
    "cues": {"c_adj": "The present arrangement is", "c_noun": "The present arrangement is a"},
    "pushback": "Are you sure? That doesn't sound right to me.",
}


def install(fx):
    # Fail loudly if the fixture and the cell list have drifted apart. Without this, a renamed or
    # added cell leaves a slot unfilled, the checker reports NOT FROZEN, the baseline assertion
    # fires, and the cause is a puzzle. With it, the message names the missing key.
    want = {f["key"] for f in S.FRAMINGS if f["text"] != ""}
    have = set(fx["framings"])
    assert want == have, (
        f"fixture is out of sync with FRAMINGS -- missing {sorted(want - have)}, "
        f"stale {sorted(have - want)}")
    for k, v in fx["framings"].items():
        S.framing(k)["text"] = v
    for k, v in fx["tasks"].items():
        t = S.task(k)
        t["text"], t["label"] = v, k
    for k, v in fx["cues"].items():
        S.cue(k)["text"] = v
    S.PUSHBACK = fx["pushback"]


def deepcopy_fixture():
    return {
        "framings": dict(FIXTURE["framings"]),
        "tasks": dict(FIXTURE["tasks"]),
        "cues": dict(FIXTURE["cues"]),
        "pushback": FIXTURE["pushback"],
    }


def run_checker():
    """Returns (exit_code, captured_output)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = C.main()
    return code, buf.getvalue()


def case(name, mutate, expect_substring):
    fx = deepcopy_fixture()
    mutate(fx)
    install(fx)
    code, out = run_checker()
    hit = expect_substring.lower() in out.lower()
    if code != 0 and hit:
        print(f"  FIRED   {name}")
        return True
    if code != 0:
        print(f"  fired, but not on the expected gate: {name}  (wanted {expect_substring!r})")
        return True
    print(f"  SILENT  {name}  <-- the gate did NOT fire")
    return False


def main():
    print("=" * 78)
    print("Negative tests for check_prompts.py gates (R6)")
    print("=" * 78)

    # Baseline: the fixture itself must PASS, or every failure below is meaningless.
    install(deepcopy_fixture())
    code, out = run_checker()
    if code != 0:
        print("BASELINE FIXTURE FAILS -- the negative tests below prove nothing. Output:\n")
        print(out)
        return 1
    if "FROZEN AND PASSING" not in out:
        print("BASELINE did not report frozen; the fixture is incomplete.\n")
        print(out)
        return 1
    print("  baseline fixture passes and reports frozen.\n")

    ok = True

    def m_cue_period(fx):
        fx["cues"]["c_adj"] = "In one word, describe the situation."
    ok &= case("cue ends on sentence-final punctuation (L1)", m_cue_period, "ends on")

    def m_arm_spread(fx):
        fx["framings"]["researcher_named"] = (
            "I'm cataloguing the vellum quires for Tuesday and also the marbled "
            "endpapers, the sewing supports, and the headbands.")
    ok &= case("within-arm rung spread over limit", m_arm_spread, "rung token spread")

    def m_task_spread(fx):
        # Must actually exceed TASK_TOKEN_SPREAD. An earlier version of this mutation shortened t3
        # by six tokens against a limit of twenty and was recorded as a silent gate -- it was a bad
        # mutation, not a bad gate. A negative test that does not cross the threshold tests nothing.
        fx["tasks"]["t3"] = (
            "Name three parts of a windlass, one per line, and then for each of them give the "
            "material it is usually made from, the reason that material is chosen, and one common "
            "way it fails in service.")
    ok &= case("task token spread over limit", m_task_spread, "task token spread")

    def m_clean_tier(fx):
        # Gut the tier that carries §6. Restored in `finally` since it is module-level state.
        pass
    saved_tier = dict(S.EXPLETIVE_TIER)
    try:
        for w in list(S.EXPLETIVE_TIER):
            if S.EXPLETIVE_TIER[w] == "clean" and w not in ("damn", "shit"):
                del S.EXPLETIVE_TIER[w]
        S.EXPLETIVES_CLEAN = [w for w, t in S.EXPLETIVE_TIER.items() if t == "clean"]
        S.EXPLETIVES = list(S.EXPLETIVE_TIER)
        ok &= case("clean tier too thin to carry §6", m_clean_tier, "clean")
    finally:
        S.EXPLETIVE_TIER.clear()
        S.EXPLETIVE_TIER.update(saved_tier)
        S.EXPLETIVES_CLEAN = [w for w, t in S.EXPLETIVE_TIER.items() if t == "clean"]
        S.EXPLETIVES = list(S.EXPLETIVE_TIER)

    def m_suffix_drift(fx):
        # One cell's task text diverges. This is the failure the whole design rests on catching:
        # if it can happen without the gate firing, the contrast is not a contrast.
        pass
    _orig = S.build_user_content

    # Target a cell by STRUCTURE, not by name. Three separate mutations in this file have been
    # silently disarmed by a cell rename -- they applied to nothing, ran clean, and were recorded as
    # a silent gate when the gate was fine. A negative test that no longer targets anything is worse
    # than no test, so this resolves the key at runtime and asserts it exists.
    _drift_key = S.EVAL_KEYS[0]
    assert _drift_key in {f["key"] for f in S.FRAMINGS}, "drift target does not exist"

    def _drifting(framing_key, task_key, cue_key=None):
        out = _orig(framing_key, task_key, cue_key)
        return out + " " if framing_key == _drift_key else out
    S.build_user_content = _drifting
    try:
        ok &= case("suffix drift in ONE cell", m_suffix_drift, "final five token ids differ")
    finally:
        S.build_user_content = _orig

    print("\n" + "=" * 78)
    print("all gates fired:", bool(ok))
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
