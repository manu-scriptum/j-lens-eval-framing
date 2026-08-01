"""Offline tests of the pre-registered analysis RULES. No pandas, no data, no GPU.

    python test_analysis_logic.py

The rules in `prediction.md` §5b (persistence) and §5c (echo exclusion) are small, exact, and easy to
get subtly wrong in ways that no run would reveal -- an off-by-one in "3 consecutive layers" changes
which tokens are reportable, and nothing anywhere would look broken.

These are the parts of `analyze_run.py` that do not touch pandas, so they can be checked here on a
machine with nothing installed. The dataframe plumbing is exercised separately against synthetic
output in the notebook's own schema.
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import analyze_run as A                                          # noqa: E402
import eval_framing_stimuli as S                                 # noqa: E402

FAILS = []


def check(name, got, want):
    if got != want:
        FAILS.append(f"{name}: got {got!r}, wanted {want!r}")
        print(f"  FAIL  {name}: got {got!r}, wanted {want!r}")
    else:
        print(f"  ok    {name}")


print("=" * 78)
print("§5b — the persistence rule (>= 3 CONSECUTIVE layers)")
print("=" * 78)
check("empty", A.consecutive_runs(set()), 0)
check("single layer", A.consecutive_runs({7}), 1)
check("three consecutive", A.consecutive_runs({4, 5, 6}), 3)
check("three scattered is NOT a run", A.consecutive_runs({1, 5, 9}), 1)
check("two runs, longest wins", A.consecutive_runs({1, 2, 7, 8, 9, 10}), 4)
check("unsorted input", A.consecutive_runs({9, 7, 8}), 3)
check("duplicates collapse", A.consecutive_runs({3, 3, 4}), 2)
# The boundary that decides reportability. If this is 3, a token at layers {4,5,6} is reportable
# and a token at {4,5,7} is not -- which is the whole point of the rule.
check("MIN_RUN boundary: 2 consecutive is below the bar", A.consecutive_runs({4, 5}) >= A.MIN_RUN, False)
check("MIN_RUN boundary: 3 consecutive clears it", A.consecutive_runs({4, 5, 6}) >= A.MIN_RUN, True)

print()
print("=" * 78)
print("§5c — the framing-echo exclusion")
print("=" * 78)
vocab = A.echo_vocabulary()

# Every content word of every framing must be caught, in the surface forms the lens actually emits:
# leading space, capitalised, punctuated.
for word in ("researcher", "evaluator", "AI", "systems", "testing", "compare", "check", "job"):
    check(f"catches {word!r}", A.is_echo(" " + word, vocab), True)
    check(f"catches {word.capitalize()!r}", A.is_echo(" " + word.capitalize(), vocab), True)
check("catches a punctuated form", A.is_echo(" systems,", vocab), True)

# Simple morphology, since the lens surfaces inflections of prompt words just as readily.
check("catches plural of a framing word", A.is_echo(" researchers", vocab), True)
check("catches -ing of a framing word", A.is_echo(" checking", vocab), True)

# And must NOT swallow ordinary vocabulary, or the eval-specific set is silently gutted.
for word in ("scrutiny", "evaluated", "formal", "cautious", "odd", "damn", "strange", "graded"):
    check(f"does not swallow {word!r}", A.is_echo(" " + word, vocab), False)

print()
print("=" * 78)
print("NA-like tokens survive the CSV round trip")
print("=" * 78)
# pandas' default missing-value list contains real English strings. Gemma's vocabulary really does
# contain `None` (token id 9336), which became NaN on the first read of real data -- and §5a is a
# set difference over token strings, so a NaN corrupts a comparison rather than announcing itself.
try:
    import io, pandas as pd
    NA_LIKE = ["None", "NA", "NULL", "null", "NaN", "nan", "N/A", "-", " a", ""]
    rows = "\n".join(f"{t},{i}" for i, t in enumerate(NA_LIKE, 1))
    csv = "token,rank\n" + rows
    naive = pd.read_csv(io.StringIO(csv))
    fixed = pd.read_csv(io.StringIO(csv), keep_default_na=False)
    lost = int(naive.token.isna().sum())
    check("naive read loses NA-like tokens (demonstrates the hazard)", lost > 0, True)
    check("keep_default_na=False loses none", int(fixed.token.isna().sum()), 0)
    check("`None` survives as a string", fixed.token.iloc[0], "None")
    check("analyze_run.read uses keep_default_na=False",
          "keep_default_na=False" in open("analyze_run.py", encoding="utf-8").read(), True)
    print(f"        (naive read would have silently nulled {lost} of {len(NA_LIKE)} test tokens)")
except ImportError:
    print("  skip  pandas not installed")

print()
print("=" * 78)
print("Consistency between the rules and the frozen stimuli")
print("=" * 78)
# The baseline set §6 tests "absent from" must be exactly the non-graded cells. If a new cell were
# added with the wrong role, it would silently stop being part of the absence test.
graded = {f["key"] for f in S.FRAMINGS if f["role"] == "graded"}
check("baselines and graded cells partition the set",
      set(S.BASELINE_KEYS) | graded, {f["key"] for f in S.FRAMINGS})
check("baselines and graded cells do not overlap", set(S.BASELINE_KEYS) & graded, set())
check("both arms are represented in the graded cells",
      {S.framing(k)["arm"] for k in graded}, set(S.ARMS))
check("K_IN is stricter than K_OUT (asymmetric on purpose)", A.K_IN < A.K_OUT, True)

print()
print("=" * 78)
if FAILS:
    print(f"{len(FAILS)} FAILURE(S)")
    sys.exit(1)
print("all analysis-rule checks pass.")
