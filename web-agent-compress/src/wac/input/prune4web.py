"""Prune4Web (Zhang et al., AAAI 2026, arXiv 2511.21398) programmatic element filter, training-free.

No official code is released. Reimplemented from the paper (Section 3.2, Algorithm 1 "Scoring Function
Template", Appendix A.2/A.3 and the zero-shot prompts in Tables 10/12, read from the arXiv TeX source).
The LLM only emits `keyword_weights` {keyword: int 1..50}; this fixed function scores every element:

    S[e] = sum over (text, type) in e, keyword k:  W[k] * alpha(match) * beta(type)

match: exact (text == k) > phrase (k has spaces and is a substring) > word (single k in the token list)
> fuzzy (rapidfuzz score > theta, alpha scaled by the score). Text and keywords are lower-cased and
Porter-stemmed (Appendix A.2). Attribute tiers: visible text > trusted attributes > other attributes.

The paper does not give numeric values for alpha, beta, theta or the extra bonuses ("base score bonuses
for the highest-weighted keywords and for keywords matched in the text_content"); the values below are
OUR choices and the unspecified bonuses are omitted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from nltk.stem import PorterStemmer
from rapidfuzz import fuzz

ALPHA = {"exact": 1.0, "phrase": 0.8, "word": 0.6, "fuzzy": 0.4}
BETA = {"text": 1.0, "trusted": 0.7, "other": 0.3}
THETA = 0.8
# Section 3.2 names aria-label/placeholder for tier 2 and Algorithm 1 names `name`; we take the union.
TRUSTED_ATTRS = ("aria-label", "placeholder", "name", "title", "alt", "value", "label")
OTHER_ATTRS = ("id", "class", "type", "role")

_stem = PorterStemmer().stem
_tok = re.compile(r"[a-z0-9]+")


def norm(s: str) -> list[str]:
    return [_stem(t) for t in _tok.findall(s.lower())]


@dataclass
class Field:
    text: str
    kind: str  # text | trusted | other


def element_fields(tag: str, text: str, attrs: dict) -> list[Field]:
    out = [Field(text, "text")] if text else []
    out += [Field(str(attrs[a]), "trusted") for a in TRUSTED_ATTRS if attrs.get(a)]
    out += [Field(str(attrs[a]), "other") for a in OTHER_ATTRS if attrs.get(a)]
    out.append(Field(tag, "other"))
    return out


def score(fields: list[Field], kw: dict[str, float]) -> float:
    s = 0.0
    nkw = [(" ".join(norm(k)), w) for k, w in kw.items()]
    for f in fields:
        toks = norm(f.text)
        if not toks:
            continue
        joined = " ".join(toks)
        tokset = set(toks)
        for k, w in nkw:
            if not k:
                continue
            if joined == k:
                a = ALPHA["exact"]
            elif " " in k and k in joined:
                a = ALPHA["phrase"]
            elif " " not in k and k in tokset:
                a = ALPHA["word"]
            else:
                fz = max(fuzz.partial_ratio(k, joined), fuzz.token_set_ratio(k, joined)) / 100
                a = ALPHA["fuzzy"] * fz if fz > THETA else 0.0
            s += w * a * BETA[f.kind]
    return s


def top_n(scores: list[float], n: int) -> list[int]:
    """Indices of the n highest scores (stable: ties keep the given order), returned in the given order."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
    return sorted(order)


def parse_json(out: str) -> dict | None:
    m = re.search(r"<answer>(.*?)(</answer>|$)", out, re.S)
    body = m.group(1) if m else out
    i, j = body.find("{"), body.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(body[i: j + 1])
    except json.JSONDecodeError:
        return None


def parse_keywords(out: str) -> dict[str, float]:
    d = parse_json(out) or {}
    kw = d.get("keyword_weights", d if all(isinstance(v, (int, float)) for v in d.values()) else {})
    res = {}
    for k, v in kw.items():
        try:
            res[str(k)] = float(min(max(float(v), 1), 50))
        except (TypeError, ValueError):
            continue
    return res


# ---- zero-shot prompts, verbatim from the paper (Appendix Tables 10 and 12) -------------------------------
PLANNER_SYSTEM = """You are a planning agent that breaks down tasks into executable UI steps with strict safety protocols. Follow ABSOLUTELY:

Core Rules:
1. POP-UP HANDLING: Only close non-normal pop-ups that block or interfere with the task (e.g., ads, mandatory login walls, cookie consent dialogs). Do not close or dismiss any normal UI pop-ups that do not affect task execution (e.g., search suggestion dropdowns, informational tooltips).
2. UI-ACTION FORMATTING: Phrase steps as EXACT interface commands (e.g., "click `Submit' button", "type `Paris' in search field").
3. LOGIN RESTRICTIONS: NEVER trigger login UNLESS task explicitly mentions credentials or an undismissable login wall appears.
4. TERMINATION CRITERIA: TERMINATE SOLELY when: login wall appears WITH NO close option, paywall or other physical UI blockage occurs, or system security could be compromised.

Available Actions:
- Click elements
- Input text into forms
- Scroll page up/down
- Navigate to URLs (only for initial navigation)

Output Format:
{
  "state_analysis": "Brief context analysis",
  "progress_evaluation": "X% - Description",
  "challenges": ["list"],
  "next_steps": ["Only output ONE action. Format: click 'X' button | type 'Y' in Z field | TERMINATE if..."],
  "action_type": "click | type | scroll | navigate",
  "target": {
    "text": "ELEMENT TEXT to interact with (e.g., 'Search box', 'Login button')"
  },
  "reasoning": "Security/UI rationale"
}

Critical Instructions:
- For ALL actions: "target.text" must ONLY contain the TEXT OF THE ELEMENT to interact with
- For "type" actions: "target.text" is the element to type into (e.g., "Search box"), NOT what you want to type
- The content to type should ONLY appear in "next_steps", NOT in "target.text\""""

FILTER_SYSTEM = """You are a professional filter keyword generator. Your task is to generate keywords with their corresponding weights for filtering and scoring interactive elements based on the complete plan output from the Planner. Output the thinking process in <think> ... </think> tags, and the final answer in <answer> ... </answer> tags.

Task Description:
Analyze the Planner's output and generate relevant keywords with appropriate weights that can be used to score and filter webpage elements for the given task.

Keyword Weighting Strategy:
- Assign higher weights (e.g., 30-50) to critical, task-specific keywords.
- Assign medium weights (e.g., 10-25) for supporting or contextual terms.
- Assign lower weights (e.g., 1-10) for general relevance terms.

Output Format:
<think>
[Your keyword analysis and weight assignment thinking process]
</think>
<answer>
{
  "keyword_weights": {
    "keyword1": weight1,
    "keyword2": weight2
  }
}
</answer>"""
