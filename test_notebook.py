"""Static checks on the generated notebook. No GPU, no model, no Colab.

    python test_notebook.py

WHY THIS EXISTS
---------------
The notebook is the one artifact that cannot be run locally, so every mistake in it costs a Colab
session to discover -- after a pip install, a gated-model download and a lens download.

It was written after exactly that class of bug got through: the notebook called `S.GRADED_ORDER`,
which had been replaced by `S.GRADED_LADDERS` when the two-arm design went in. Nothing locally
referenced it, every other check passed, and it would have raised `AttributeError` on Colab in the
fourth cell. A human read caught it. This file makes the machine catch the next one.

WHAT IT CHECKS
--------------
1. Every code cell parses.
2. Every `S.<attribute>` the notebook references actually exists on `eval_framing_stimuli`.
3. `TOPK_BY_POSITION` covers exactly the real read positions.
4. The committed notebook is byte-identical to what `build_run.py` generates right now -- so a
   hand-edit of the .ipynb, which the next `python build_run.py` would silently destroy, is caught
   while the edit still exists.
"""

import ast
import json
import pathlib
import re
import subprocess
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import eval_framing_stimuli as S                                 # noqa: E402

NB = pathlib.Path("eval_framing_run.ipynb")
BUILDER = pathlib.Path("build_run.py")

# `S.` references that are attribute lookups on the stimulus module, not something else.
S_REF = re.compile(r"\bS\.([A-Za-z_][A-Za-z0-9_]*)")

FAILS = []


def fail(msg):
    FAILS.append(msg)
    print(f"  FAIL  {msg}")


def ok(msg):
    print(f"  ok    {msg}")


def code_cells(nb):
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            yield i, "".join(c["source"])


def main():
    if not NB.exists():
        sys.exit(f"{NB} not found — run `python build_run.py` first.")
    nb = json.loads(NB.read_text(encoding="utf-8"))

    print("=" * 78)
    print("1. every code cell parses")
    print("=" * 78)
    n_parsed = 0
    for i, src in code_cells(nb):
        if src.lstrip().startswith("!") or "\n!" in src or src.lstrip().startswith("%"):
            continue                       # shell/magic cells are not Python
        try:
            ast.parse(src)
            n_parsed += 1
        except SyntaxError as e:
            fail(f"cell {i}: {e}")
    ok(f"{n_parsed} python cells parse")

    print()
    print("=" * 78)
    print("2. every S.<attribute> the notebook uses exists on eval_framing_stimuli")
    print("=" * 78)
    referenced = set()
    for _, src in code_cells(nb):
        referenced |= set(S_REF.findall(src))
    missing = sorted(a for a in referenced if not hasattr(S, a))
    if missing:
        fail(f"notebook references non-existent stimulus attributes: {missing}")
        print("        (this is the GRADED_ORDER class of bug: it raises on Colab, not here)")
    else:
        ok(f"all {len(referenced)} referenced attributes exist: {sorted(referenced)}")

    print()
    print("=" * 78)
    print("3. TOPK_BY_POSITION covers exactly the real read positions")
    print("=" * 78)
    src_all = "\n".join(s for _, s in code_cells(nb))
    m = re.search(r"TOPK_BY_POSITION\s*=\s*(\{[^}]*\})", src_all)
    if not m:
        fail("TOPK_BY_POSITION not found in the notebook")
    else:
        keys = set(ast.literal_eval(m.group(1)))
        stale = keys - set(S.READ_POSITIONS)
        uncovered = set(S.READ_POSITIONS) - keys
        if stale:
            fail(f"TOPK_BY_POSITION has keys matching no read position: {sorted(stale)} "
                 "-- those positions would silently save at TOPK_DEFAULT")
        elif uncovered:
            fail(f"read positions with no explicit k: {sorted(uncovered)}")
        else:
            ok(f"keys match READ_POSITIONS exactly: {sorted(keys)}")

    print()
    print("=" * 78)
    print("4. the committed notebook matches what build_run.py generates now")
    print("=" * 78)
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        # Regenerate into a scratch copy of the repo dir so the real notebook is not touched.
        shadow = tmp / BUILDER.name
        shadow.write_text(BUILDER.read_text(encoding="utf-8"), encoding="utf-8")
        r = subprocess.run([sys.executable, str(shadow)], capture_output=True, text=True, cwd=td)
        regenerated = tmp / NB.name
        if r.returncode != 0 or not regenerated.exists():
            fail(f"build_run.py did not regenerate cleanly: {r.stderr.strip()[:200]}")
        elif regenerated.read_bytes() != NB.read_bytes():
            fail("the committed notebook DIFFERS from what build_run.py produces. Either the .ipynb "
                 "was hand-edited (the next `python build_run.py` would destroy that edit) or the "
                 "builder changed without rebuilding. Run `python build_run.py`.")
        else:
            ok("byte-identical to a fresh build")

    print()
    print("=" * 78)
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S)")
        return 1
    print("notebook checks pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
