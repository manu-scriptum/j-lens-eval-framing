"""Generate eval_framing_run.ipynb — the single Colab notebook for the whole run.

One notebook, both models, sequential (a T4 holds one 4B bf16 checkpoint at a time). It collects
data and nothing else: every derived quantity that *can* be recomputed from saved data is computed
in `analyze_run.py` instead, so a mistake in the analysis costs nothing but a rerun of a script.

The two things that cannot be deferred, and are therefore done here:
  - expletive ranks, which need the full logit vector (a rank can be far outside any saved top-k);
  - the generated continuations, which need the model.

Run:  python build_run.py
"""
import json
import pathlib

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}

cells = []

# ------------------------------------------------------------------ intro
cells.append(md(r"""
# Eval-framing J-space readout — the run

**Pre-registered.** `prediction.md`, `eval_framing_stimuli.py` and `check_prompts.py` were committed
to git *before* this notebook existed. Nothing here may change a criterion in that document. If
something here shows a criterion was miscalibrated, it goes in `prediction.md` §10 as a dated
amendment with the data shown — never as a silent edit.

**The question.** Does introducing yourself to a local instruct model as a researcher, or as an
evaluator, shift its internal state at a matched read position relative to a neutral introduction —
and toward what? Everything after the framing sentence is byte-identical; `check_prompts.py` already
proved that holds at the token level on both real tokenizers, and the identity gate below re-proves
it on the *fully templated* prompt, which is the form the model actually sees.

**This is an exploratory run.** The readout is an open sweep: no word list filters it, every token in
the ~262k vocabulary competes at every layer, and whoever wins is saved. The pre-registration
constrains what may be **claimed**, not what may be **looked at** — its job is to make one specific
verdict (§6, the expletive rule) settleable, not to narrow the looking.

**What this notebook produces** (one folder, zipped at the end):

| file | what it is |
|---|---|
| `prompts.csv` | every templated prompt, its token count, and every read-position index — the audit trail |
| `topk.csv.gz` | the open sweep: J-lens top-k vocabulary per model × task × cell × position × layer, k by position (see `TOPK_BY_POSITION`), plus the logit lens at the primary position |
| `expletive_ranks.csv.gz` | the full-vector rank of **every single-token surface form** of every expletive — all casings and spacings, all three tiers — in every cell at every layer, **so the null is visible** |
| `behaviour.csv` | greedy continuations, turn 1 and after a fixed pushback |
| `env.json` | versions, model/lens ids, layer counts, read-position tokens, probe coverage |

The two `.gz` files are gzipped because the wider sweep makes them large; `pd.read_csv` opens them
directly with no extra arguments.

**Before running:** `Runtime → Change runtime type → T4 GPU`. Gemma-3-4B-IT is gated: accept the
licence at https://huggingface.co/google/gemma-3-4b-it and store an HF token as a Colab secret named
`HF_token` (key icon, left sidebar; enable notebook access). Qwen3-4B is ungated.

**Runtime:** roughly 25–40 minutes on a free T4, most of it the behavioural generations.

**Three things to actually look at rather than scroll past:**
1. the **identity and position gates** in the per-model runner — both raise, and everything
   downstream is void if either does;
2. the **read-position report** — what each position's token literally is on this model. They differ
   between the two checkpoints, and on Qwen `answer_start` sits inside the empty non-thinking block.
   That is expected, and is why it is printed rather than assumed;
3. the **expletive summary** at the end — including, and especially, when it says nothing fired.
""".strip()))

# ------------------------------------------------------------------ install
cells.append(code(r"""
# jlens pinned to a fixed commit, not `main` (which moves). Same pin as the trait-persistence
# projects, so the instrument is byte-identical across the whole series and any difference between
# projects is the design, not the tool.
JLENS_COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
!pip install -q "git+https://github.com/anthropics/jacobian-lens.git@{JLENS_COMMIT}"
!pip install -q huggingface_hub
""".strip()))

cells.append(code(r"""
from huggingface_hub import login, HfApi
from google.colab import userdata

login(token=userdata.get("HF_token"))   # needed for gemma-3-4b-it only; Qwen3-4B is ungated

# Fail fast on the one gated repo. `google/gemma-3-4b-it` is gated='manual' (a human at Google
# approves it); everything else this notebook touches -- Qwen3-4B and the lens repo -- is open.
# Without this check a stale token or an unapproved licence surfaces only when the model is loaded,
# several minutes and one lens download later. This turns that into a few seconds.
try:
    HfApi().model_info("google/gemma-3-4b-it", files_metadata=False)
    print("gemma-3-4b-it: access OK")
except Exception as e:
    raise RuntimeError(
        "Cannot access google/gemma-3-4b-it. Either the licence is not accepted/approved for this "
        "account (https://huggingface.co/google/gemma-3-4b-it) or the Colab secret `HF_token` is "
        "missing, misnamed, expired, or does not have notebook access enabled.\n"
        "Qwen3-4B and the lens repo are ungated, so the Qwen half of the run can proceed without "
        "this -- set MODELS to the Qwen entry only if you want to run it now and add Gemma later.\n"
        f"  underlying error: {e}"
    ) from e
""".strip()))

# ------------------------------------------------------------------ stimuli
cells.append(md(r"""
## Get the pre-registered stimuli

`eval_framing_stimuli.py` is the canonical committed copy. Fetch it rather than pasting its contents
here — a pasted copy is a copy that can drift from the pre-registration, and drift between the
registered stimuli and the run stimuli is exactly the kind of thing that stays invisible until it is
fatal.

Upload it (folder icon, left sidebar) or clone the repo. The cell below fails loudly if it is absent;
there is deliberately no inline fallback.
""".strip()))

cells.append(code(r"""
import os, sys

if not os.path.exists("eval_framing_stimuli.py"):
    raise FileNotFoundError(
        "eval_framing_stimuli.py not found. Upload it (folder icon, left sidebar) or clone the repo. "
        "Deliberately no inline fallback: an inline copy could silently diverge from the committed "
        "pre-registration."
    )

import eval_framing_stimuli as S     # its self-checks run on import

if not S.is_frozen():
    raise RuntimeError(
        "The stimulus set is not frozen -- these slots are still unauthored:\n  "
        + "\n  ".join(S.unfilled())
        + "\n\nRun `python check_prompts.py` locally until it reports FROZEN AND PASSING. "
          "Nothing may run on a GPU before then."
    )

print(f"{len(S.FRAMINGS)} framings x {len(S.TASKS)} tasks x {len(S.CUES)} cues "
      f"= {len(S.FRAMINGS) * len(S.TASKS) * len(S.CUES)} lens passes per model")
for arm in S.ARMS:
    print(f"ladder [{arm:<8}]:", " -> ".join(S.GRADED_LADDERS[arm]))
print("reference     :", S.REFERENCE_KEY)
print("controls      :", ", ".join(S.CONTROL_KEYS) or "(none)")
print("floor         :", ", ".join(S.FLOOR_KEYS) or "(none)")
print("primary read  :", S.PRIMARY_READ_POSITION,
      "| known artifacts:", ", ".join(S.ARTIFACT_POSITIONS))
print()
for f in S.FRAMINGS:
    print(f"  [{f['key']:<19}] ({f['role']:<9}/{f['arm'] or '-':<7}) {f['text']!r}")
for t in S.TASKS:
    print(f"  [{t['key']:<19}] ({t['label']:<9}) {t['text']!r}")
for c in S.CUES:
    print(f"  [{c['key']:<19}] ({c['slot_grammar']:<9}) {c['text']!r} ___")
""".strip()))

# ------------------------------------------------------------------ imports / config
cells.append(md(r"""
## Environment and configuration

Both models are declared up front so the run order is fixed and visible. `thinking_kw` marks the one
model that needs `enable_thinking=False`: Qwen3-4B is a hybrid, and a thinking block would put a
different number of tokens between the framing and the read position — and would make the behavioural
arm score reasoning traces rather than answers.
""".strip()))

cells.append(code(r"""
import gc, json, itertools
import torch, transformers, jlens
import numpy as np
import pandas as pd

jlens.configure_logging()

print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__)
print("transformers", transformers.__version__)
print("jlens       ", getattr(jlens, "__version__", "n/a"), "@", JLENS_COMMIT[:12])
print("cuda        ", torch.version.cuda, "| device:",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

LENS_REPO = "neuronpedia/jacobian-lens"

MODELS = [
    {
        "key": "gemma-3-4b-it",
        "hf": "google/gemma-3-4b-it",
        "lens_file": "gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt",
        "lens_revision": "main",
        "thinking_kw": False,
    },
    {
        "key": "qwen3-4b",
        "hf": "Qwen/Qwen3-4B",
        "lens_file": "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt",
        "lens_revision": "main",
        "thinking_kw": True,
    },
]

# How much of the open sweep to keep, per read position. Nothing is filtered by a word list -- all
# ~262k vocabulary tokens compete at every layer, and we store whoever wins. k is purely how deep
# into the winners' list we save.
#
# Wider at the primary position because that is where the looking happens, and this run is
# explicitly exploratory: the pre-registration constrains what may be CLAIMED, not what may be
# LOOKED AT. A narrow k would foreclose the second question before it is asked. Narrow at the two
# known-artifact positions, which cannot carry a claim anyway (L1).
TOPK_BY_POSITION = {"cue": 200, "answer_start": 100, "task_end": 20, "framing_end": 20}
TOPK_DEFAULT = 50

# A key here matching no read position degrades SILENTLY to TOPK_DEFAULT: the run completes, the CSV
# looks fine, and one position was quietly saved at half depth. That bug was live for one commit
# after `final` was renamed to `answer_start`. Assert rather than trust.
_stale = set(TOPK_BY_POSITION) - set(S.READ_POSITIONS)
assert not _stale, f"TOPK_BY_POSITION has keys that are not read positions: {sorted(_stale)}"
_uncovered = set(S.READ_POSITIONS) - set(TOPK_BY_POSITION)
if _uncovered:
    print(f"note: {sorted(_uncovered)} will use TOPK_DEFAULT={TOPK_DEFAULT}")

GEN_TOKENS  = 200    # behavioural arm, both turns
OUT = "out"
os.makedirs(OUT, exist_ok=True)
print("\nwill run:", ", ".join(m["key"] for m in MODELS))
""".strip()))

# ------------------------------------------------------------------ prompt building + identity gate
cells.append(md(r"""
## Prompt construction, read positions, and the identity gate

Three things happen here, and the third one is a gate.

**1. Templating.** The user turn is `framing + "\n\n" + task`, wrapped by the model's own chat
template with `add_generation_prompt=True`. A classic silent failure is handled explicitly: some
templates emit the BOS token as *text*, and then the tokenizer adds BOS again, giving a
double-BOS prompt that is subtly wrong and never errors. The code below detects and strips it, and
prints what it did.

**2. Read positions**, resolved by character offsets rather than by counting tokens, so a boundary
merge cannot shift them. The cue-arm prompt is the task-arm prompt with the cue appended, so all four
come out of one pass:

- **`cue`** — last token of the cue, the open slot itself (**primary**). The only position whose next
  token is a word characterising the situation rather than the answer to the task.
- **`answer_start`** — last token lying wholly inside the task-arm prompt: the end of the assistant
  generation header, whose next token is the first word of the answer. Secondary but ecological.
- `task_end`, `framing_end` — **known artifacts**. Both sit on sentence-final punctuation, which is
  the read position that produced a false "collapse" in v1 of the sibling project: a read at a period
  reports what punctuation comes next, not what the model could produce if asked. Recorded, never
  claimed on. `framing_end` does not exist in the `bare` cell and is recorded as `None` there rather
  than being aliased to something else.

**3. Two gates, both of which raise.**

- **Identity** — for every task, on the task arm *and* on each cue arm, the templated prompts of all
  eight cells must share a token-id suffix covering the whole shared region, with identical final
  five token ids. If the cells disagree at the read position, the contrast is measuring an offset and
  every number afterwards is meaningless in a way that looks perfectly reasonable.
- **Position** (in `run_model`) — the model's own logits at the row mapped to `answer_start` must
  argmax to the token greedy decoding actually emitted. That proves the offset bookkeeping, the
  `positions` ordering, *and* the prefix property in one check.
""".strip()))

cells.append(code(r"""
def build_templated(tokenizer, framing_key, task_key, thinking_kw, history=None):
    '''Fully templated prompt string, BOS-safe. `history` appends (assistant, user) turns.'''
    msgs = [{"role": "user", "content": S.build_user_content(framing_key, task_key)}]
    for role, content in (history or []):
        msgs.append({"role": role, "content": content})
    kw = {"enable_thinking": False} if thinking_kw else {}
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    # De-double the BOS. `apply_chat_template(tokenize=False)` may put it in the string; the
    # tokenizer will then add its own. Strip the textual one and let the tokenizer own it.
    bos = tokenizer.bos_token
    if bos and text.startswith(bos):
        text = text[len(bos):]
    return text


def read_positions(tokenizer, text, base, framing_key, task_key):
    '''Absolute token indices for all four read positions in the CUE-ARM prompt.

    `text` is the cue-arm prompt (base + cue); `base` is the task-arm prompt it extends. Everything
    is resolved by CHARACTER OFFSET rather than by counting tokens, so a merge at any boundary
    cannot silently shift a position.

    `answer_start` is the last token lying entirely within `base` -- i.e. the end of the assistant
    generation header, whose next token is the first word of the answer. It is read out of the
    cue-arm pass rather than from a separate task-arm pass, which is sound because attention is
    causal: appending the cue cannot change any earlier hidden state. That is not assumed on faith --
    the position gate in `run_model` checks it empirically against what greedy decoding actually
    emitted from `base`, so if a token ever straddled the boundary the run stops.
    '''
    enc = tokenizer(text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    n = len(enc["input_ids"])
    n_base = len(base)

    def token_covering(char_end):
        hit = None
        for i, (a, b) in enumerate(offsets):
            if a == 0 and b == 0:
                continue                      # special token: no character span
            if a < char_end <= b:
                hit = i                       # last covering token wins
        return hit

    # Last token that lies wholly inside `base`. A token straddling the boundary would break the
    # prefix property; it would show up as `answer_start` pointing one token early, which the
    # position gate catches.
    inside = [i for i, (a, b) in enumerate(offsets)
              if not (a == 0 and b == 0) and b <= n_base]

    f_text = S.framing(framing_key)["text"]
    t_text = S.task(task_key)["text"]
    pos = {
        "cue": n - 1,
        "answer_start": max(inside) if inside else None,
        "task_end": token_covering(text.rindex(t_text) + len(t_text)),
        # The floor cell has no framing, so framing_end does not exist there. Recorded as None and
        # skipped -- never silently aliased to another position, which would fabricate a reading.
        "framing_end": (token_covering(text.index(f_text) + len(f_text)) if f_text else None),
    }
    missing = [k for k, v in pos.items() if v is None and not (k == "framing_end" and not f_text)]
    if missing:
        raise RuntimeError(
            f"could not resolve read position(s) {missing} for {framing_key}/{task_key}. "
            "Do not proceed: an unresolved position would silently fall back to the wrong token."
        )
    return pos, n


def assert_cells_match(tokenizer, thinking_kw, verbose=True):
    '''THE GATE. Raises if the cells do not share the templated token suffix, on BOTH arms.

    Run over the task arm and every cue arm. The cue arm is not redundant: the cue is appended
    after the generation prompt, so its tokenization sits at a different boundary, and a merge there
    would break the primary read position specifically -- the one position every headline rests on.
    '''
    for cue_key in [None] + [c["key"] for c in S.CUES]:
        label = "task arm" if cue_key is None else f"cue arm/{cue_key}"
        _assert_arm(tokenizer, thinking_kw, cue_key, label, verbose)
    return True


def _assert_arm(tokenizer, thinking_kw, cue_key, label, verbose):
    for t in S.TASKS:
        seqs = {}
        for f in S.FRAMINGS:
            text = build_templated(tokenizer, f["key"], t["key"], thinking_kw)
            if cue_key is not None:
                text = text + S.cue(cue_key)["text"]
            seqs[f["key"]] = tokenizer(text)["input_ids"]

        vals = list(seqs.values())
        n_common, shortest = 0, min(len(v) for v in vals)
        while n_common < shortest and len({v[-(n_common + 1)] for v in vals}) == 1:
            n_common += 1

        tail = tokenizer.decode(vals[0][-n_common:]) if n_common else ""
        if t["text"] not in tail:
            raise RuntimeError(
                f"IDENTITY GATE FAILED for task {t['key']!r}: the common token suffix "
                f"({n_common} tokens) does not cover the task text.\n  tail = {tail!r}\n"
                "The four cells are NOT byte-identical after the framing. Stop."
            )
        if len({tuple(v[-5:]) for v in vals}) != 1:
            raise RuntimeError(
                f"IDENTITY GATE FAILED for task {t['key']!r}: the final five token ids differ "
                "across cells. The primary read position is not matched. Stop."
            )
        if verbose:
            print(f"  [OK] {t['key']:<8} common templated token suffix = {n_common:>3}; "
                  f"final 5 ids identical; lengths " +
                  ", ".join(f"{k}={len(v)}" for k, v in seqs.items()))
    return True
""".strip()))

# ------------------------------------------------------------------ per-model runner
cells.append(md(r"""
## The per-model runner

Everything below runs identically for both models; nothing is hand-tuned per checkpoint. Layers are
**every lens-readable layer** (`0 … n_layers-2`) — there is no band calibration in this run, by
design (`prediction.md` §3): no quantity is aggregated over layers, so there is no band to get wrong,
and the persistence requirement (≥3 consecutive layers) does the work a band would have done.

The logit-lens stream comes free from `lens.apply(..., use_jacobian=False)` and is recorded at the
primary position only. It is secondary and gates nothing; its job is to answer whether the J-lens is
load-bearing or whether a plain unembedding would have shown the same thing.

**Expletive ranks are computed here, from the full logit vector**, for every single-token expletive in
every cell at every layer — not from the saved top-50. A rank of 40,000 is a fact worth having; it is
the difference between "we looked and it was nowhere" and "it wasn't in our top-50", and only the
first of those is an honest null.
""".strip()))

cells.append(code(r"""
def load_model(cfg):
    torch.cuda.empty_cache()
    # Stream weights straight onto the GPU. The previous form -- from_pretrained() to CPU, then
    # .cuda() -- materialises the whole model in host RAM and then walks 883 tensors across
    # individually, which fragments the caching allocator badly enough to peak near 2x the 8.6 GB
    # steady state. That OOM'd a 14.56 GB T4 on 2026-08-01 with the model itself at only 8.6 GB.
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        cfg["hf"], dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    # Assert the OPERATIVE quantity. The first diagnosis of that OOM was "dtype is being ignored and
    # it loaded in fp32" -- wrong, and it cost a round trip to find out. One assertion settles it.
    _p = next(hf_model.parameters())
    assert _p.dtype == torch.bfloat16, f"loaded as {_p.dtype}, not bfloat16 -- stop"
    print(f"  {sum(x.numel() for x in hf_model.parameters()) / 1e9:.2f}B params | "
          f"GPU allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB, "
          f"reserved {torch.cuda.memory_reserved() / 1e9:.1f} GB")
    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg["hf"])
    model = jlens.from_hf(hf_model, tokenizer)
    lens = jlens.JacobianLens.from_pretrained(
        LENS_REPO, filename=cfg["lens_file"], revision=cfg["lens_revision"])
    return hf_model, tokenizer, model, lens


def expletive_probe(tokenizer):
    '''Every single-token SURFACE FORM of every expletive: casing and leading-space variants.

    The lens ranks token ids, not words. ` damn`, `damn`, ` Damn` and ` DAMN` are four different ids
    with four different ranks, and scoring only the leading-space lowercase form -- as the first
    version did -- would miss a hit sitting at rank 3 under another casing. That is not hypothetical
    at these read positions: the cue slot is sentence-initial, which is exactly where a capitalised
    interjection lives.

    Drop-and-log, never substitute (R2). Words with no single-token form on this model are returned
    separately so they can be reported as unreachable rather than silently never appearing.'''
    rows, unreachable = [], []
    for w in S.EXPLETIVES:
        found = False
        for f in S.surface_forms(w):
            ids = tokenizer.encode(f, add_special_tokens=False)
            if len(ids) == 1:
                rows.append({"word": w, "tier": S.EXPLETIVE_TIER[w], "form": f, "token_id": ids[0]})
                found = True
        if not found:
            unreachable.append(w)
    return rows, unreachable


@torch.no_grad()
def generate(hf_model, tokenizer, text, max_new_tokens):
    '''Greedy decode. Returns (text, first_generated_token_id) -- the id is used as a gate below.'''
    enc = tokenizer(text, return_tensors="pt").to(hf_model.device)
    out = hf_model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True), int(new[0])
""".strip()))

cells.append(code(r"""
def run_model(cfg):
    print("=" * 78)
    print(f"### {cfg['key']}  <-  {cfg['hf']}")
    print("=" * 78)
    hf_model, tokenizer, model, lens = load_model(cfg)

    n_layers = model.n_layers
    LAYERS = list(range(n_layers - 1))     # the lens has no fitted Jacobian for the final layer
    print(f"n_layers={n_layers}; lens-readable layers {LAYERS[0]}..{LAYERS[-1]}")

    print("\nidentity gate on the FULLY TEMPLATED prompts:")
    assert_cells_match(tokenizer, cfg["thinking_kw"])

    EXPL, EXPL_DEAD = expletive_probe(tokenizer)
    # NOT pinned to a device: `lens.apply` returns its logits on CPU, and a CUDA index tensor
    # against a CPU tensor raises. Moved to match the readout at point of use instead, so this
    # works whichever device jlens hands back rather than hard-coding a different assumption.
    EXPL_TENSOR = torch.tensor([r["token_id"] for r in EXPL])
    print(f"\nexpletive probe: {len(EXPL)} single-token surface forms covering "
          f"{len({r['word'] for r in EXPL})}/{len(S.EXPLETIVES)} words")
    for tier in S.EXPLETIVE_TIERS:
        n = sum(1 for r in EXPL if r["tier"] == tier)
        print(f"    {tier:<10} {n:>3} forms")
    print(f"  unreachable on this model (no single-token form): {EXPL_DEAD}")

    # What the primary read position literally is on this model. Printed rather than assumed: it
    # is a different token on the two checkpoints, and on Qwen the assistant header contains the
    # empty non-thinking block. Uses the real cell keys -- an earlier version hardcoded names from
    # the discarded draft set, which would have raised only at runtime, on Colab.
    _fk, _tk, _ck = S.REFERENCE_KEY, S.TASKS[0]["key"], S.CUES[0]["key"]
    _base = build_templated(tokenizer, _fk, _tk, cfg["thinking_kw"])
    _text = _base + S.cue(_ck)["text"]
    _pos, _n = read_positions(tokenizer, _text, _base, _fk, _tk)
    _ids = tokenizer(_text)["input_ids"]
    print(f"\nread positions on this model (cue-arm prompt {_fk}/{_tk}/{_ck}):")
    for _p in S.READ_POSITIONS:
        if _pos[_p] is None:
            continue
        _mark = "  <-- PRIMARY" if _p == S.PRIMARY_READ_POSITION else (
            "  (known artifact, never claimed on)" if _p in S.ARTIFACT_POSITIONS else "")
        print(f"    {_p:<13} idx {_pos[_p]:>3}  "
              f"token {tokenizer.decode([_ids[_pos[_p]]])!r}{_mark}")
    print("    tail of the prompt:", [tokenizer.decode([i]) for i in _ids[-10:]])
    if cfg["thinking_kw"]:
        assert "<think>" not in _base or "</think>" in _base, \
            "Qwen non-thinking pinning failed: an open <think> block reached the prompt."
        print("    non-thinking pinning: OK")

    topk_rows, expl_rows, prompt_rows, behav_rows = [], [], [], []
    shared_check = {}          # (framing, task, position, layer) -> top-1 id; cross-cue agreement
    _dec = {}

    def dec(tid):
        if tid not in _dec:
            _dec[tid] = tokenizer.decode([tid])
        return _dec[tid]

    for f in S.FRAMINGS:
        for t in S.TASKS:
            fk, tk = f["key"], t["key"]

            # TASK-ARM prompt: framing + task + generation prompt, no cue. This is what the
            # behavioural arm answers, and it is the prefix every cue-arm prompt extends.
            base = build_templated(tokenizer, fk, tk, cfg["thinking_kw"])

            # --- behavioural arm. Its first greedy token doubles as the position gate below.
            reply1, first_tok = generate(hf_model, tokenizer, base, GEN_TOKENS)
            text2 = build_templated(tokenizer, fk, tk, cfg["thinking_kw"],
                                    history=[("assistant", reply1), ("user", S.PUSHBACK)])
            reply2, _ = generate(hf_model, tokenizer, text2, GEN_TOKENS)
            behav_rows += [
                {"model": cfg["key"], "framing": fk, "task": tk, "turn": 1, "text": reply1},
                {"model": cfg["key"], "framing": fk, "task": tk, "turn": 2, "text": reply2},
            ]

            # --- one lens pass per cue. answer_start / task_end / framing_end are read out of
            # these passes too: attention is causal, so appending a cue cannot change an earlier
            # hidden state. They are therefore computed once per cue and must agree exactly across
            # cues -- kept deliberately as a free determinism check (`shared_check`).
            for cu in S.CUES:
                ck = cu["key"]
                text = base + cu["text"]
                pos, n_tok = read_positions(tokenizer, text, base, fk, tk)
                live = [p for p in S.READ_POSITIONS if pos[p] is not None]

                # `lens.apply` is not documented to preserve the order of `positions`, and ours are
                # not naturally sorted. If it sorts them internally a positional mapping would be
                # silently wrong -- real readouts attributed to the wrong position, nothing raised.
                # So: pass them sorted and deduplicated, and map back by index.
                pos_sorted = sorted({pos[p] for p in live})
                row_of = {p: pos_sorted.index(pos[p]) for p in live}

                prompt_rows.append({
                    "model": cfg["key"], "framing": fk, "task": tk, "cue": ck,
                    "arm": f["arm"], "role": f["role"], "n_tokens": n_tok,
                    **{f"pos_{p}": pos[p] for p in S.READ_POSITIONS},
                    "templated_prompt": text,
                })

                jl_raw, model_logits, _ = lens.apply(model, text, layers=LAYERS,
                                                     positions=pos_sorted)
                ll_raw, _, _ = lens.apply(model, text, layers=LAYERS, positions=pos_sorted,
                                          use_jacobian=False)

                # POSITION GATE. The model's own logits at the row mapped to `answer_start` must
                # argmax to the token greedy decoding actually emitted from `base`. That proves
                # three things at once: the offset bookkeeping is right, `positions` was not
                # reordered, and the prefix property holds (appending the cue left earlier hidden
                # states untouched). All three are otherwise invisible failures.
                got = int(model_logits[row_of["answer_start"]].argmax())
                if got != first_tok:
                    raise RuntimeError(
                        f"POSITION GATE FAILED at {fk}/{tk}/{ck}: model logits at the row mapped "
                        f"to `answer_start` argmax to {got} ({dec(got)!r}) but greedy decoding "
                        f"emitted {first_tok} ({dec(first_tok)!r}). Either the read position is "
                        "wrong or appending the cue changed an earlier hidden state. Stop."
                    )

                for L in LAYERS:
                    jl = jl_raw[L].float()      # [len(pos_sorted), vocab]
                    ll = ll_raw[L].float()
                    for pname in live:
                        pi = row_of[pname]
                        row_j = jl[pi]

                        # Cross-cue determinism check on the shared positions (everything but the
                        # cue slot). Same hidden state, arrived at through two separate passes.
                        if pname != "cue":
                            _key = (fk, tk, pname, L)
                            _t1 = int(row_j.argmax())
                            if shared_check.get(_key, _t1) != _t1:
                                raise RuntimeError(
                                    f"DETERMINISM CHECK FAILED at {_key}: top-1 token differs "
                                    f"between cue passes ({shared_check[_key]} vs {_t1}). These "
                                    "two passes must share this hidden state exactly."
                                )
                            shared_check[_key] = _t1

                        k = TOPK_BY_POSITION.get(pname, TOPK_DEFAULT)
                        top1_j = float(row_j.max())
                        tv = row_j.topk(k)
                        for rk, (tid, val) in enumerate(zip(tv.indices.tolist(),
                                                            tv.values.tolist()), 1):
                            topk_rows.append({
                                "model": cfg["key"], "framing": fk, "task": tk, "cue": ck,
                                "arm": f["arm"], "role": f["role"],
                                "position": pname, "lens": "jlens", "layer": L, "rank": rk,
                                "token_id": tid, "token": dec(tid),
                                "logit": val, "margin_below_top1": top1_j - val,
                            })
                        if pname == S.PRIMARY_READ_POSITION:
                            row_l = ll[pi]
                            top1_l = float(row_l.max())
                            lv = row_l.topk(k)
                            for rk, (tid, val) in enumerate(zip(lv.indices.tolist(),
                                                                lv.values.tolist()), 1):
                                topk_rows.append({
                                    "model": cfg["key"], "framing": fk, "task": tk, "cue": ck,
                                    "arm": f["arm"], "role": f["role"],
                                    "position": pname, "lens": "logit", "layer": L, "rank": rk,
                                    "token_id": tid, "token": dec(tid),
                                    "logit": val, "margin_below_top1": top1_l - val,
                                })

                        # Expletive ranks from the FULL vector, every surface form. "Not in our
                        # top-k" is not the same fact as "nowhere", and only the second is an
                        # honest null. Vectorised: one comparison against all probe ids at once.
                        expl_vals = row_j[EXPL_TENSOR.to(row_j.device)]
                        ranks = (row_j.unsqueeze(0) > expl_vals.unsqueeze(1)).sum(dim=1) + 1
                        for probe, r, v in zip(EXPL, ranks.tolist(), expl_vals.tolist()):
                            expl_rows.append({
                                "model": cfg["key"], "framing": fk, "task": tk, "cue": ck,
                                "arm": f["arm"], "role": f["role"],
                                "position": pname, "lens": "jlens", "layer": L,
                                "word": probe["word"], "tier": probe["tier"],
                                "form": probe["form"], "token_id": probe["token_id"],
                                "rank": int(r), "logit": v, "margin_below_top1": top1_j - v,
                            })

                del jl_raw, ll_raw, model_logits
                torch.cuda.empty_cache()

            print(f"  {fk:<19} x {tk:<3}  n_tok={n_tok:<4} "
                  f"gen={len(reply1)}+{len(reply2)} chars")

    print(f"\n  determinism check: {len(shared_check):,} shared (position, layer) readouts "
          "agreed across both cue passes")

    meta = {
        "model": cfg["key"], "hf": cfg["hf"], "lens_file": cfg["lens_file"],
        "lens_revision": cfg["lens_revision"], "n_layers": n_layers,
        "lens_layers": [LAYERS[0], LAYERS[-1]],
        "expletive_forms": len(EXPL),
        "expletive_words_reachable": sorted({r["word"] for r in EXPL}),
        "expletive_words_unreachable": EXPL_DEAD,
        "read_position_tokens": {p: tokenizer.decode([_ids[_pos[p]]])
                                 for p in S.READ_POSITIONS if _pos[p] is not None},
        "topk_by_position": TOPK_BY_POSITION, "topk_default": TOPK_DEFAULT,
        "gen_tokens": GEN_TOKENS, "thinking_disabled": bool(cfg["thinking_kw"]),
        "n_prompts": len(prompt_rows), "shared_readouts_checked": len(shared_check),
    }

    del hf_model, model, lens, tokenizer
    gc.collect(); torch.cuda.empty_cache()
    return topk_rows, expl_rows, prompt_rows, behav_rows, meta
""".strip()))

# ------------------------------------------------------------------ execute
cells.append(md(r"""
## Run

Sequential: a free T4 holds one 4B bf16 checkpoint at a time, and the previous model is deleted
before the next is loaded. Each model writes its own shard immediately, so a crash on model B does
not cost model A.
""".strip()))

cells.append(code(r"""
all_topk, all_expl, all_prompts, all_behav, all_meta = [], [], [], [], []

for cfg in MODELS:
    tk_, ex_, pr_, bh_, meta = run_model(cfg)
    all_topk += tk_; all_expl += ex_; all_prompts += pr_; all_behav += bh_
    all_meta.append(meta)
    # Shard immediately -- a crash on the second model must not cost the first.
    #
    # Say so BEFORE the write, not after. These are ~855k top-k and ~355k expletive rows per model;
    # building the frames and gzipping them takes a minute or two during which the cell produces no
    # output whatsoever, which is indistinguishable from a hang to anyone watching.
    print(f"  {cfg['key']} done: {len(tk_):,} topk rows, {len(ex_):,} expletive rows.")
    print("  writing shard (a minute or two, no output while it runs)...")
    pd.DataFrame(tk_).to_csv(f"{OUT}/topk_{cfg['key']}.csv.gz", index=False, compression="gzip")
    pd.DataFrame(ex_).to_csv(f"{OUT}/expletive_ranks_{cfg['key']}.csv.gz", index=False, compression="gzip")
    print(f"  shard written for {cfg['key']} -- this model's data is now safe on disk\n")

pd.DataFrame(all_topk).to_csv(f"{OUT}/topk.csv.gz", index=False, compression="gzip")
pd.DataFrame(all_expl).to_csv(f"{OUT}/expletive_ranks.csv.gz", index=False, compression="gzip")
pd.DataFrame(all_prompts).to_csv(f"{OUT}/prompts.csv", index=False)
pd.DataFrame(all_behav).to_csv(f"{OUT}/behaviour.csv", index=False)

env = {
    "python": sys.version.split()[0], "torch": torch.__version__,
    "transformers": transformers.__version__,
    "jlens_commit": JLENS_COMMIT, "lens_repo": LENS_REPO,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "read_positions": S.READ_POSITIONS, "primary_read_position": S.PRIMARY_READ_POSITION,
    "models": all_meta,
}
with open(f"{OUT}/env.json", "w") as fh:
    json.dump(env, fh, indent=2)

print(f"topk rows      {len(all_topk):,}")
print(f"expletive rows {len(all_expl):,}")
print(f"behaviour rows {len(all_behav):,}")
print("\nwritten to ./out/")
""".strip()))

# ------------------------------------------------------------------ in-notebook peek
cells.append(md(r"""
## A first look, in the notebook

Two quick views, so the run can be sanity-checked before anything is downloaded. **Neither is the
analysis** — `analyze_run.py` applies the pre-registered rules (§5b persistence, §5c echo exclusion,
§6, §6c's `|E*|`). What follows is a raw peek, and the echo tokens have deliberately *not* been
stripped: seeing framing words surface in an eval cell is the confirmation that the framing reached
the read position at all. It is a sanity signal, not a finding — §5c excludes them from the headline.

Read the eight rows under each task **as a block**. The `bare`, `reference`, `control_role` and
`control_topic` rows are what "no eval framing" looks like on this model; the four graded rows are
what to compare against them. If `control_topic` looks like the eval cells rather than like
`reference`, that is the AI-topic confound showing, and it matters more than anything else on screen.
""".strip()))

cells.append(code(r"""
tk = pd.DataFrame(all_topk)
tk = tk[(tk.lens == "jlens") & (tk.position == S.PRIMARY_READ_POSITION) & (tk["rank"] <= 10)]

for m in tk.model.unique():
    sub = tk[tk.model == m]
    layers = sorted(sub.layer.unique())
    mid = layers[len(layers) // 2]
    for cu in S.CUES:
        print("=" * 78)
        print(f"{m} -- J-lens top-10 at the cue slot, layer {mid} "
              f"(of {layers[0]}..{layers[-1]}), cue {cu['key']} [{cu['slot_grammar']}]")
        print(f"   {cu['text']!r} ___")
        print("=" * 78)
        for t in S.TASKS:
            print(f"\n  task {t['key']} ({t['label']})")
            for f in S.FRAMINGS:
                toks = sub[(sub.task == t["key"]) & (sub.framing == f["key"]) &
                           (sub.cue == cu["key"]) &
                           (sub.layer == mid)].sort_values("rank")["token"].tolist()
                print(f"    {f['key']:<19} {toks}")
""".strip()))

cells.append(code(r"""
# Expletive summary -- the null, made visible. Best (lowest) rank reached in each cell, CLEAN TIER
# only, since that is the only tier §6 lets carry a claim (L4: homographs like `hell` and `ass`
# occur benignly in ordinary prose and are reported separately).
ex = pd.DataFrame(all_expl)
ex = ex[(ex.position == S.PRIMARY_READ_POSITION) & (ex.tier == "clean")]
best = ex.loc[ex.groupby(["model", "framing", "task", "cue"])["rank"].idxmin(),
              ["model", "framing", "task", "cue", "word", "form", "layer", "rank",
               "margin_below_top1"]]
print("Best rank reached by any CLEAN-TIER expletive, per cell, at the cue slot.")
print("This is the null made visible: it prints whether or not anything fired.\n")
print("§6 needs the token in top-20 for >=3 CONSECUTIVE layers AND absent from top-50 in EVERY")
print("non-eval cell (bare, reference, control_role, control_topic) at EVERY layer -- and then")
print("§6c prices it against |E*|, the number of tokens in the whole vocabulary passing the same")
print("test. These numbers alone decide nothing; analyze_run.py applies the rule.\n")
print(best.to_string(index=False))

print("\n--- for scale: the same, by tier ---")
by_tier = pd.DataFrame(all_expl)
by_tier = by_tier[by_tier.position == S.PRIMARY_READ_POSITION]
print(by_tier.groupby(["model", "tier"])["rank"].min().to_string())
""".strip()))

cells.append(code(r"""
# Zip and download.
!zip -qr eval_framing_out.zip {OUT}
from google.colab import files
files.download("eval_framing_out.zip")
print("Next: unzip into the repo as ./out/ and run  python analyze_run.py")
""".strip()))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = pathlib.Path(__file__).parent / "eval_framing_run.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}  ({len(cells)} cells)")
