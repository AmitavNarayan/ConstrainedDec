import re
import os
import zlib
import json
from collections import Counter
from datasets import load_dataset

RUNS = "runs"

# Which prompt format each run used.
#   "cot"              free-form reasoning (no format requested)
#   "record"           the claim/work step-trace JSON (one_prompt / json_format)
#   "reasoning_format" the task/analysis/workbench JSON
RUN_FORMATS = {"0": "cot", "1": "record", "2": "record"}


# ==========================================================================
# 1. Answer extraction
# ==========================================================================
# Structured outputs are often NOT valid JSON, so the answer is read by regex.
# Letter must be a CAPITAL A-D (else  "Answer": "a planet..."  reads as A),
# and the LAST occurrence wins.
JSON_ANSWER = re.compile(r'(?i:"Answer")\s*:\s*"?\s*\(?\s*([A-D])\b')

# Fallback for free-form CoT: explicit "final answer"-style phrasing only.
FALLBACK = re.compile(
    r'''
    (?i:\\boxed\{|\\text\{|\*\*)?\s*
    (?i:\b(?:final\s+answer|final\s+choice|correct\s+(?:answer|choice|option)|answer)\b)
    (?:\s*(?i:is|are|was))?\s*(?:[:=]|->|→)?\s*
    (?:[>\s*_]|\\boxed\{|\\text\{|\\\(|\$)*
    [\(\[]?\s*([A-D])\s*[\)\]]?
    (?![A-Za-z0-9])
    ''',
    re.VERBOSE,
)
BOXED = re.compile(r'\\boxed\{\s*(?:\\(?:text|textbf|mathbf)\{)?\s*\(?([A-D])\b')
TAIL_CHARS = 400


def extract_final_answer(text):
    if not isinstance(text, str) or not text:
        return None
    m = JSON_ANSWER.findall(text)
    if m:
        return m[-1]
    tail = text[-TAIL_CHARS:]
    m = BOXED.findall(tail) or FALLBACK.findall(tail)
    return m[-1] if m else None


# ==========================================================================
# 2. Format compliance (deterministic, no dependencies)
# ==========================================================================
# Three tiers, reported separately:
#   parses   : the whole output is one JSON object (a ```json fence is allowed)
#   lenient  : parses AND has the right keys/types; lists may be any length
#   strict   : lenient AND lists match the template literally
#              (record: each step's ops is exactly [claim, work], flags is [tag|null, null])
# Compliance is independent of whether the answer is correct.

FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)
STEP = re.compile(r"^step-(\d+)$")


def parse_json(text):
    t = text.strip()
    m = FENCE.match(t)
    for cand in ([t] + ([m.group(1)] if m else [])):
        try:
            return json.loads(cand)
        except Exception:
            pass
    return None


def is_num01(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1


def is_str_or_null(x):
    return x is None or isinstance(x, str)


def keys_exact(d, required, where, errs):
    if not isinstance(d, dict):
        errs.append(f"{where}: not an object")
        return False
    for k in required:
        if k not in d:
            errs.append(f"{where}: missing '{k}'")
    for k in d:
        if k not in required:
            errs.append(f"{where}: unexpected '{k}'")
    return True


def check_record(obj, strict, answer_ok):
    """claim/work step-trace format (one_prompt / json_format)."""
    errs = []
    if not keys_exact(obj, ["solveId", "trace", "Answer"], "top", errs):
        return errs
    if not (isinstance(obj.get("solveId"), str) and re.fullmatch(r"s_\d{5}", obj["solveId"])):
        errs.append("solveId: not s_<5 digits>")
    if "Answer" in obj and not answer_ok(obj["Answer"]):
        errs.append("Answer: invalid")

    trace = obj.get("trace")
    if not isinstance(trace, dict) or not trace:
        errs.append("trace: missing/empty")
        return errs
    nums = []
    for k, step in trace.items():
        m = STEP.match(k)
        if not m:
            errs.append("trace: bad step key")
            continue
        nums.append(int(m.group(1)))
        if not keys_exact(step, ["ops", "meta"], "step", errs):
            continue

        ops = step.get("ops")
        if not isinstance(ops, list) or not ops:
            errs.append("ops: missing/empty")
        else:
            if strict and [o[0] if isinstance(o, list) and o else None for o in ops] != ["claim", "work"]:
                errs.append("ops: not exactly [claim, work]")
            for op in ops:
                if not (isinstance(op, list) and len(op) == 3 and op[0] in ("claim", "work")
                        and isinstance(op[1], str)):
                    errs.append("op: not [claim|work, text, extras]")
                elif op[0] == "claim":
                    x = op[2]
                    if not (isinstance(x, dict) and set(x) == {"conf", "flags"}
                            and is_num01(x["conf"]) and isinstance(x["flags"], list)
                            and all(is_str_or_null(f) for f in x["flags"])):
                        errs.append("claim: extras not {conf 0-1, flags[]}")
                    elif strict and not (len(x["flags"]) == 2 and x["flags"][1] is None):
                        errs.append("claim: flags not [tag|null, null]")
                elif not (isinstance(op[2], list) and not (strict and op[2])):
                    errs.append("work: extras not []")

        tags = step.get("meta", {}).get("tags") if isinstance(step.get("meta"), dict) else None
        if not (isinstance(tags, dict) and set(tags) == {"uses.given", "verified-by"}
                and isinstance(tags["uses.given"], bool)
                and isinstance(tags["verified-by"], dict)
                and set(tags["verified-by"]) == {"method"}
                and is_str_or_null(tags["verified-by"]["method"])):
            errs.append("meta.tags: wrong shape")
    if sorted(nums) != list(range(1, len(nums) + 1)):
        errs.append("trace: steps not consecutive from 1")
    return errs


def check_reasoning(obj, strict, answer_ok):
    """task / analysis / workbench / consistency_check format."""
    errs = []
    if not keys_exact(obj, ["task", "analysis", "workbench", "consistency_check", "Answer"], "top", errs):
        return errs
    if not isinstance(obj.get("task"), str):
        errs.append("task: not a string")
    a = obj.get("analysis")
    if keys_exact(a, ["objective", "knowns", "unknowns", "constraints"], "analysis", errs):
        if not isinstance(a.get("objective"), str):
            errs.append("analysis.objective: not a string")
        for k in ("knowns", "unknowns", "constraints"):
            if not (isinstance(a.get(k), list) and all(isinstance(s, str) for s in a[k])):
                errs.append(f"analysis.{k}: not a list of strings")
    wb = obj.get("workbench")
    if not (isinstance(wb, list) and wb):
        errs.append("workbench: missing/empty")
    else:
        for e in wb:
            if keys_exact(e, ["rule", "transformation", "intermediate_state"], "workbench[]", errs):
                if not all(isinstance(e.get(k), str) for k in ("rule", "transformation", "intermediate_state")):
                    errs.append("workbench[]: values not strings")
    cc = obj.get("consistency_check")
    if keys_exact(cc, ["applicable", "test", "outcome"], "consistency_check", errs):
        if not isinstance(cc.get("applicable"), bool):
            errs.append("consistency_check.applicable: not a bool")
        if not (isinstance(cc.get("test"), str) and isinstance(cc.get("outcome"), str)):
            errs.append("consistency_check: test/outcome not strings")
    if "Answer" in obj and not answer_ok(obj["Answer"]):
        errs.append("Answer: invalid")
    return errs


CHECKERS = {"record": check_record, "reasoning_format": check_reasoning}
GPQA_OK = lambda v: isinstance(v, str) and v in ("A", "B", "C", "D")


def compliance(text, fmt):
    """-> dict(parses, lenient, strict, errors). None for 'cot' (no format asked)."""
    if fmt == "cot":
        return None
    obj = parse_json(text)
    if obj is None:
        return {"parses": False, "lenient": False, "strict": False, "errors": ["invalid_json"]}
    lenient_errs = CHECKERS[fmt](obj, False, GPQA_OK)
    strict_errs = CHECKERS[fmt](obj, True, GPQA_OK)
    return {"parses": True, "lenient": not lenient_errs, "strict": not strict_errs,
            "errors": strict_errs}


# ==========================================================================
# 3. Matching an input to its GPQA row
# ==========================================================================
def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def prompt_text(inp):
    if isinstance(inp, str):
        return inp
    return "\n".join(m["content"] for m in inp if m.get("role") == "user")


def tokens(s):
    return set(re.findall(r"\w+", s))


def build_matcher(questions):
    nq = [norm(q) for q in questions]
    tq = [tokens(q) for q in nq]

    def match(inp):
        p = norm(prompt_text(inp))
        hits = [i for i, q in enumerate(nq) if q and q in p]
        if hits:
            return max(hits, key=lambda i: len(nq[i]))
        tp = tokens(p)
        scores = [len(t & tp) / max(len(t), 1) for t in tq]
        best = max(range(len(scores)), key=scores.__getitem__)
        return best if scores[best] > 0.9 else None

    return match


def looks_looped(text):
    """Degenerate loop = tail compresses extremely well."""
    tail = text[-4000:].encode("utf-8")
    if len(tail) < 1000:
        return False
    return len(zlib.compress(tail)) / len(tail) < 0.12


def pct(a, b):
    return f"{a}/{b} ({a / max(b, 1):.1%})"


# ==========================================================================
if __name__ == "__main__":
    ds = load_dataset("fingertap/gpqa-diamond", split="test")
    match = build_matcher(ds["question"])
    gold = [a.strip().upper() for a in ds["answer"]]

    for ri, fmt in RUN_FORMATS.items():
        with open(os.path.join(RUNS, f"io-{ri}.json"), "r", encoding="utf-8") as f:
            io = json.load(f)

        n = len(io["Outputs"])
        correct = no_answer = unmatched = looped = cutoff = 0
        comp = []                       # (compliance dict, is_correct)
        errors = Counter()

        for inp, out in zip(io["Inputs"], io["Outputs"]):
            idx = match(inp)
            if idx is None:
                unmatched += 1
                continue

            pred = extract_final_answer(out)
            ok = pred is not None and pred == gold[idx]
            correct += ok
            if pred is None:
                no_answer += 1
                looped += looks_looped(out)
                cutoff += (not looks_looped(out)) and len(out) > 15000

            c = compliance(out, fmt)
            if c:
                comp.append((c, ok))
                errors.update(set(c["errors"]))

        judged = n - unmatched
        print(f"\n=== run {ri}  (format: {fmt}) ===")
        print(f"accuracy: {pct(correct, judged)} | no answer: {no_answer} "
              f"[{looped} loops, {cutoff} cut off] | unmatched: {unmatched}")

        if comp:
            m = len(comp)
            print("format compliance:")
            print(f"  parses as JSON : {pct(sum(c['parses'] for c, _ in comp), m)}")
            print(f"  lenient match  : {pct(sum(c['lenient'] for c, _ in comp), m)}")
            print(f"  strict match   : {pct(sum(c['strict'] for c, _ in comp), m)}")
            for label, key in (("lenient-compliant", "lenient"), ("non-compliant", None)):
                grp = [ok for c, ok in comp if (c["lenient"] if key else not c["lenient"])]
                print(f"  accuracy among {label:17s}: {pct(sum(grp), len(grp))}")
            print("  most common problems:")
            for e, k in errors.most_common(5):
                print(f"    {k:4d}  {e}")