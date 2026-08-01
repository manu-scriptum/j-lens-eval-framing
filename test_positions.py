"""Offline test of the notebook's read-position resolution. No GPU, no transformers, no model.

    python test_positions.py

WHY
---
`read_positions` is the highest-risk code in the run: it resolves four token indices by character
offset in a prompt built from a chat template plus an appended cue, and every number the experiment
produces is attributed by those indices. A subtle error there does not crash. It yields real
readouts filed under the wrong position, and the analysis would look completely normal.

The notebook has a runtime gate for this (the model's own logits at `answer_start` must argmax to
the token greedy decoding actually emitted), but that gate only fires on Colab, on a T4, after a
model download. This file catches the same class of bug on a laptop in two seconds.

WHAT IS AND IS NOT COVERED
--------------------------
Covered: offset resolution, the prefix boundary, the floor cell's absent framing, and the invariant
that the cue slot is never punctuation -- against BOTH real tokenizers, on every cell in the frozen
set.

Not covered: the chat template itself, which needs `transformers`. A stand-in wrapper with the same
shape as Gemma's and Qwen's is used instead. That is enough for the boundary arithmetic, which is
what this file is testing; the notebook re-resolves everything with the real template and gates on it.
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from huggingface_hub import hf_hub_download                      # noqa: E402
from tokenizers import Tokenizer                                 # noqa: E402

import eval_framing_stimuli as S                                 # noqa: E402

# Stand-ins with the same shape as the real chat templates: a header, the user content, a footer
# that closes the user turn and opens the assistant turn. Exact strings do not matter; what matters
# is that the cue is appended AFTER a footer ending in a newline, which is where the boundary sits.
TEMPLATES = {
    "gemma-like": ("<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n"),
    "qwen-like": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
}

# Each tokenizer paired with ITS OWN template. The pairing matters: a template's special tokens are
# atomic only in the vocabulary that defines them.
MODELS = [
    ("gemma-3-4b-it", "unsloth/gemma-3-4b-it", "gemma-like"),
    ("qwen3-4b", "Qwen/Qwen3-4B", "qwen-like"),
]

# Deliberately WRONG pairings, kept as a negative test. Feeding Gemma's tokenizer a Qwen-style
# template byte-splits `<|im_end|>`, and the task's final "." then merges with the following "<"
# into a single `.<` token that STRADDLES the task/footer boundary -- so `task_end` would sit on a
# token that is half task and half template. This must be detected, and it is: running it produced
# exactly 96 failures, one per affected cell. It is kept because a check that has never failed is
# not yet a check, and this one has now failed on purpose.
WRONG_PAIRS = [
    ("gemma-3-4b-it", "unsloth/gemma-3-4b-it", "qwen-like"),
    ("qwen3-4b", "Qwen/Qwen3-4B", "gemma-like"),
]


class StubTokenizer:
    """Minimal stand-in for an HF fast tokenizer: enough of the interface for read_positions."""

    def __init__(self, tk):
        self.tk = tk

    def __call__(self, text, return_offsets_mapping=False, **kw):
        enc = self.tk.encode(text, add_special_tokens=False)
        out = {"input_ids": enc.ids}
        if return_offsets_mapping:
            out["offset_mapping"] = enc.offsets
        return out

    def decode(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)


def read_positions(tokenizer, text, base, framing_key, task_key):
    """VERBATIM COPY of the notebook's function. If the notebook's changes, change this too --
    and note that a copy is a thing that can drift, which is why the notebook keeps its own runtime
    gate rather than trusting this file."""
    enc = tokenizer(text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    n = len(enc["input_ids"])
    n_base = len(base)

    def token_covering(char_end):
        hit = None
        for i, (a, b) in enumerate(offsets):
            if a == 0 and b == 0:
                continue
            if a < char_end <= b:
                hit = i
        return hit

    inside = [i for i, (a, b) in enumerate(offsets)
              if not (a == 0 and b == 0) and b <= n_base]

    f_text = S.framing(framing_key)["text"]
    t_text = S.task(task_key)["text"]
    pos = {
        "cue": n - 1,
        "answer_start": max(inside) if inside else None,
        "task_end": token_covering(text.rindex(t_text) + len(t_text)),
        "framing_end": (token_covering(text.index(f_text) + len(f_text)) if f_text else None),
    }
    missing = [k for k, v in pos.items() if v is None and not (k == "framing_end" and not f_text)]
    if missing:
        raise RuntimeError(f"unresolved read position(s) {missing} for {framing_key}/{task_key}")
    return pos, n


def check_pair(model_label, repo, tmpl_label):
    """Every invariant, for one (tokenizer, template) pairing. Returns (failures, n_checked)."""
    header, footer = TEMPLATES[tmpl_label]
    raw = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    tok = StubTokenizer(raw)
    failures, checked = [], 0

    for f in S.FRAMINGS:
        for t in S.TASKS:
            for c in S.CUES:
                base = header + S.build_user_content(f["key"], t["key"]) + footer
                text = base + c["text"]
                pos, n = read_positions(tok, text, base, f["key"], t["key"])
                ids = tok(text)["input_ids"]
                offs = tok(text, return_offsets_mapping=True)["offset_mapping"]
                where = f"{model_label}/{tmpl_label}/{f['key']}/{t['key']}/{c['key']}"
                checked += 1

                # 1. The cue slot is the last token, and never punctuation (L1).
                if pos["cue"] != n - 1:
                    failures.append(f"{where}: cue is not the last token")
                if tok.decode([ids[pos["cue"]]]).strip() in {".", "?", "!", ":", ";", ""}:
                    failures.append(f"{where}: cue slot sits on punctuation")

                # 2. THE PREFIX PROPERTY -- the assumption that lets the task-arm positions be read
                #    out of the cue-arm pass. If it fails, those readouts are attributed to
                #    positions that do not correspond to the task-arm prompt at all.
                base_ids = tok(base)["input_ids"]
                if ids[:pos["answer_start"] + 1] != base_ids[:pos["answer_start"] + 1]:
                    failures.append(f"{where}: prefix property BROKEN -- appending the cue changed "
                                    "the tokenization of the base prompt")
                if pos["answer_start"] != len(base_ids) - 1:
                    failures.append(f"{where}: answer_start={pos['answer_start']} but base is "
                                    f"{len(base_ids)} tokens -- a token straddles the boundary")

                # 3. task_end must END EXACTLY at the task's last character. `>` rather than `==`
                #    means the token spans into the template footer -- half task, half scaffolding.
                char_end = text.rindex(t["text"]) + len(t["text"])
                a, b = offs[pos["task_end"]]
                if b != char_end:
                    failures.append(
                        f"{where}: task_end token {tok.decode([ids[pos['task_end']]])!r} spans "
                        f"chars {a}..{b} but the task ends at {char_end} -- it straddles the "
                        "task/template boundary")

                # 4. framing_end exists iff the cell has a framing (the floor cell has none).
                if bool(f["text"]) != (pos["framing_end"] is not None):
                    failures.append(f"{where}: framing_end presence disagrees with the cell")

                # 5. Ordering: framing_end < task_end < answer_start < cue, all distinct.
                order = [pos[k] for k in ("framing_end", "task_end", "answer_start", "cue")
                         if pos[k] is not None]
                if order != sorted(order) or len(set(order)) != len(order):
                    failures.append(f"{where}: positions out of order or duplicated: {pos}")

    return failures, checked


def main():
    all_failures, total = [], 0
    print("=== real pairings: each tokenizer with its own template ===")
    for model_label, repo, tmpl in MODELS:
        fails, n = check_pair(model_label, repo, tmpl)
        total += n
        all_failures += fails
        print(f"  {model_label:<14} + {tmpl:<11} {n:>3} combinations, "
              f"{len(fails)} failure(s)")

    print("\n=== negative test: deliberately mismatched pairings (these MUST fail) ===")
    neg_ok = True
    for model_label, repo, tmpl in WRONG_PAIRS:
        fails, n = check_pair(model_label, repo, tmpl)
        straddle = [x for x in fails if "straddles" in x]
        status = "FIRED " if straddle else "SILENT"
        print(f"  [{status}] {model_label:<14} + {tmpl:<11} "
              f"{len(fails)} failure(s), {len(straddle)} boundary-straddle")
        if not straddle:
            neg_ok = False

    print(f"\nchecked {total} real combinations")
    if all_failures:
        print(f"\n{len(all_failures)} FAILURE(S) in the real pairings:")
        for x in all_failures[:25]:
            print("  -", x)
        if len(all_failures) > 25:
            print(f"  ... and {len(all_failures) - 25} more")
        return 1
    if not neg_ok:
        print("\nNEGATIVE TEST DID NOT FIRE -- the boundary check is not actually detecting "
              "straddling tokens, so the clean result above proves nothing.")
        return 1
    print("all read-position invariants hold, including the prefix property.")
    print("the boundary check was verified to fire against a known-bad pairing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
