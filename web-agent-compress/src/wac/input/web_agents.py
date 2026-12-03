"""Training-free adaptations of published web-agent observation pipelines to the MM-Mind2Web vpdom setting.

Sources (prompts copied verbatim; see docs/EXPERIMENTS.md §3.8):
  MindAct   github.com/OSU-NLP-Group/Mind2Web @ 33bd95c (MIT). Candidate ranker = released checkpoint
            osunlp/MindAct_CandidateGeneration_deberta-v3-base @ 92d3ddcb; candidate text from
            candidate_generation/dataloader.py::format_candidate; LLM multi-choice prompt and tournament loop from
            action_prediction/{llm_prompt.json, dataloader.py::format_input_multichoice, metric.py::evaluate_dataset_llm}.
  SeeAct    github.com/OSU-NLP-Group/SeeAct @ 2434627 (OpenRAIL-S). Offline "text_choice" prompts
            (src/data_utils/prompts.py exp4_prompt_dict, format_prompt_utils.py), batches 16/16/17 by y location
            (image_utils.batch_elements_by_locality_16_16_17).
  FocusAgent github.com/imenelydiaker/AgentLab @ 9873a71 (ServiceNow/AgentLab PR #302, Apache-2.0),
            focus_agent/{llm_retriever_prompt.py, llm_retriever_utils.py, utils.py}: default "line" retriever,
            no screenshot / history / examples, keep_structure=False.
  LCoW      github.com/dgjun32/lcow_iclr2025 @ 9190caa. The trained contextualizer checkpoint is not released, so we
            use the repo's self-contextualization prompt (webarena_src/prompt.py::format_rephrase_prompt, the
            webarena_eval_selfctx.py path) with the same LLM; the <extraction> replaces the DOM.
"""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path

import lxml.etree
import torch

from wac.vendor import mind2web_dom_utils as DU

VENDOR = Path(__file__).resolve().parents[1] / "vendor"


# ------------------------------------------------------------------------------------------------ MindAct
def format_candidate(dom_tree, candidate, keep_html_brackets=False):
    """Mind2Web candidate_generation/dataloader.py::format_candidate (verbatim logic)."""
    node_tree = DU.prune_tree(dom_tree, [candidate["backend_node_id"]])
    c_node = node_tree.xpath("//*[@backend_node_id]")[0]
    if c_node.getparent() is not None:
        c_node.getparent().remove(c_node)
        ancestor_repr, _ = DU.get_tree_repr(node_tree, id_mapping={}, keep_html_brackets=keep_html_brackets)
    else:
        ancestor_repr = ""
    subtree_repr, _ = DU.get_tree_repr(c_node, id_mapping={}, keep_html_brackets=keep_html_brackets)
    subtree_repr = " ".join(subtree_repr.split()[:100]) if subtree_repr.strip() else ""
    if ancestor_repr.strip():
        ancestor_repr = re.sub(r"\s*\(\s*", "/", ancestor_repr)
        ancestor_repr = re.sub(r"\s*\)\s*", "", ancestor_repr)
        ancestor_repr = " ".join(ancestor_repr.split()[-50:])
    else:
        ancestor_repr = ""
    return f"ancestors: {ancestor_repr}\n" + f"target: {subtree_repr}"


def mindact_query(task: str, previous: list[str]) -> str:
    return f"task is: {task}\nPrevious actions: {'; '.join(previous[-3:])}"


class MindActRanker:
    """sentence-transformers CrossEncoder(num_labels=1, max_length=512) equivalent: DeBERTa-v3 pair input
    [CLS] candidate [SEP] query [SEP], longest_first truncation, sigmoid score. The HF fast/slow DeBERTa tokenizer
    fails to load in this image (protobuf gencode/runtime mismatch), so sentencepiece is used directly; for
    DeBERTa-v3 the token ids are the spm ids ([PAD]=0, [CLS]=1, [SEP]=2)."""

    def __init__(self, path: str, device):
        import sentencepiece as spm
        from transformers import AutoModelForSequenceClassification
        self.sp = spm.SentencePieceProcessor(model_file=str(Path(path) / "spm.model"))
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        self.device = device

    def _pair(self, a: str, b: str, max_len=512):
        x, y = self.sp.encode(a), self.sp.encode(b)
        while len(x) + len(y) + 3 > max_len:
            (x if len(x) >= len(y) else y).pop()
        return [1] + x + [2] + y + [2]

    @torch.inference_mode()
    def score(self, cands: list[str], query: str, bs=32) -> list[float]:
        out = []
        for i in range(0, len(cands), bs):
            ids = [self._pair(c, query) for c in cands[i: i + bs]]
            L = max(map(len, ids))
            inp = torch.zeros(len(ids), L, dtype=torch.long)
            att = torch.zeros(len(ids), L, dtype=torch.long)
            for j, s in enumerate(ids):
                inp[j, : len(s)] = torch.tensor(s)
                att[j, : len(s)] = 1
            lo = self.model(input_ids=inp.to(self.device), attention_mask=att.to(self.device)).logits[:, 0]
            out += torch.sigmoid(lo.float()).tolist()
        return out


def format_input_multichoice(cleaned_html, task, previous, candidate_ids, previous_k=5, keep_html_brackets=True):
    """Mind2Web action_prediction/dataloader.py::format_input_multichoice (gt=-1 path)."""
    dom_tree = lxml.etree.fromstring(cleaned_html)
    dom_tree = DU.prune_tree(dom_tree, candidate_ids)
    tree_repr, id_mapping = DU.get_tree_repr(dom_tree, id_mapping={}, keep_html_brackets=keep_html_brackets)
    choices = []
    for node in dom_tree.xpath("//*[@backend_node_id]"):
        choices.append([node.attrib["backend_node_id"], " ".join(
            DU.get_tree_repr(node, id_mapping=id_mapping, keep_html_brackets=keep_html_brackets)[0].split()[:10])])
    seq_input = ("Based on the HTML webpage above, try to complete the following task:\n"
                 f"Task: {task}\nPrevious actions:\n")
    if previous:
        for action in previous[-previous_k:]:
            seq_input += f"{action}\n"
    else:
        seq_input += "None\n"
    seq_input += ("What should be the next action? Please select from the following choices "
                  "(If the correct action is not in the page above, please select A. 'None of the above'):\n\n"
                  "A. None of the above\n")
    for idx, choice in enumerate(choices):
        seq_input += f"{chr(66 + idx)}. {choice[1]}\n"
    return tree_repr, seq_input, choices


def mindact_llm_messages(seq_context: str, seq_in: str) -> list[dict]:
    tmpl = json.loads((VENDOR / "mind2web_llm_prompt.json").read_text())
    tmpl[-1]["content"] = f"'''\n{seq_context}\n'''\n\n{seq_in}"
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in tmpl]


def mindact_parse(text: str):
    """metric.py::postprocess_action_llm -> (option letter, op, value)."""
    text = text.strip()
    o = re.search(r"Answer: (A|B|C|D|E|F)", text)
    a = re.search(r"Action: (CLICK|SELECT|TYPE)", text)
    v = re.search(r"Value: (.*)$", text, re.MULTILINE)
    return (o.group(1) if o else "A"), (a.group(1) if a else None), (v.group(1).strip() if v else "")


# ------------------------------------------------------------------------------------------------ SeeAct
SEEACT_SYS = '''Imagine that you are imitating humans doing web navigation for a task step by step. At each stage, you can see the webpage like humans by a screenshot and know the previous actions before the current step decided by yourself through recorded history. You need to decide on the first following action to take. You can click an element with the mouse, select an option, or type text with the keyboard. (For your understanding, they are like the click(), select_option() and type() functions in playwright respectively) One next step means one operation within the three.'''
SEEACT_QUESTION = '''The screenshot below shows the webpage you see. Follow the following guidance to think step by step before outlining the next action step at the current stage:

(Current Webpage Identification)
Firstly, think about what the current webpage is.

(Previous Action Analysis)
Secondly, combined with the screenshot, analyze each step of the previous action history and their intention one by one. Particularly, pay more attention to the last step, which may be more related to what you should do now as the next step.

(Screenshot Details Analysis)
Closely examine the screenshot to check the status of every part of the webpage to understand what you can operate with and what has been set or completed. You should closely examine the screenshot details to see what steps have been completed by previous actions even though you are given the textual previous actions. Because the textual history may not clearly and sufficiently record some effects of previous actions, you should closely evaluate the status of every part of the webpage to understand what you have done.

(Next Action Based on Webpage and Analysis)
Then, based on your analysis, in conjunction with human web browsing habits and the logic of web design, decide on the following action. And clearly outline which element in the webpage users will operate with as the first next target element, its detailed location, and the corresponding operation.

To be successful, it is important to follow the following rules:
1. You should only issue a valid action given the current observation.
2. You should only issue one action at a time'''
SEEACT_REFERRING = """(Reiteration)
First, reiterate your next target element, its detailed location, and the corresponding operation.

(Multichoice Question)
Below is a multi-choice question, where the choices are elements in the webpage. From the screenshot, find out where and what each one is on the webpage. Then, determine whether one matches your target element. Please examine the choices one by one. Choose the matching one. If multiple options match your answer, choose the most likely one by re-examining the screenshot, the choices, and your further reasoning."""
SEEACT_ELEMENT = """(Final Answer)
Finally, conclude your answer using the format below. Ensure your answer is strictly adhering to the format provided below. Please do not leave any explanation in your answers of the final standardized format part, and this final part should be clear and certain. The element choice, action, and value should be in three separate lines.

Format:

ELEMENT: The uppercase letter of your choice."""
SEEACT_ACTION = "ACTION: Choose an action from {CLICK, TYPE, SELECT}."
SEEACT_VALUE = ("VALUE: Provide additional input based on ACTION.\n\nThe VALUE means:\nIf ACTION == TYPE, specify the "
                "text to be typed.\nIf ACTION == SELECT, specify the option to be chosen.\nIf ACTION == CLICK, "
                "write \"None\".")


def seeact_option_name(i: int) -> str:
    return string.ascii_uppercase[i] if i < 26 else string.ascii_uppercase[(i - 26) // 26] + string.ascii_uppercase[(i - 26) % 26]


def seeact_query(task: str, previous: list[str]) -> str:
    q = "You are asked to complete the following task: " + task + "\n\n" + "Previous Actions:\n"
    for a in previous:
        q += a + "\n"
    return q + "\n" + SEEACT_QUESTION


def seeact_referring(choices: list[str]) -> tuple[str, str]:
    """generate_new_referring_prompt + format_options; returns (prompt, none-option letter)."""
    mc = "".join(f"{seeact_option_name(i)}. {c}\n" for i, c in enumerate(choices))
    none = seeact_option_name(len(choices))
    mc += f"{none}. None of the other options match the correct element"
    opt = (f"If none of these elements match your target element, please select {none}. None of the other options "
           f"match the correct element.\n") + mc + "\n\n"
    return SEEACT_REFERRING + "\n\n" + opt + SEEACT_ELEMENT + "\n\n" + SEEACT_ACTION + "\n\n" + SEEACT_VALUE, none


def seeact_batches(idx_y: list[tuple[int, float]]) -> list[list[int]]:
    s = [i for i, _ in sorted(idx_y, key=lambda t: t[1])]
    return [b for b in (s[:16], s[16:33], s[33:50]) if b]


# ------------------------------------------------------------------------------------------------ FocusAgent
FOCUS_SYS = """\
Your are part of a web agent who's job is to solve a task. Your are
currently at a step of the whole episode, and your job is to extract the
relevant information for solving the task. An agent will execute the task
after you on the subset that you extracted. Make sure to extract sufficient
information to be able to solve the task, but also remove information
that is irrelevant to reduce the size of the observation and all the distractions.
"""
FOCUS_INSTRUCTION = """\
# Instructions
Extract the lines that can be relevant for the task at this step of completion.
A final AXTree will be built from these lines. It should contain enough information to understand the state of the page,
the current step and to perform the right next action, including buttons, links and any element to interact with.
Returning less information then needed leads to task failure. Make sure to return enough information.

Golden Rules:
- Be extensive and not restrictive. It is always better to return more lines rather than less.
- If unsure whether a line is relevant, keep it.

Expected answer format:
<think>
Reason about which lines of the AxTree should be kept to achieve the goal specified in # Goal.
</think>
<answer>
A list of line numbers ranges that are relevant to achieve the goal. For example: [(10,12), (123, 456)]
</answer>
"""


def focus_messages(goal: str, tree: str) -> list[dict]:
    lines = tree.strip().splitlines()
    numbered = "\n".join(f"{i + 1:>4} {line}" for i, line in enumerate(lines))
    user = f"""\
{FOCUS_INSTRUCTION}

# Goal:
{goal}

# Observation:
{numbered}

Please provide your reasoning and the list of line numbers ranges that are relevant to achieve the goal.
"""
    return [{"role": "system", "content": [{"type": "text", "text": FOCUS_SYS}]},
            {"role": "user", "content": [{"type": "text", "text": user}]}]


def focus_keep(answer_text: str) -> list[int] | None:
    """parse <answer>, clean_list -> 1-indexed line numbers; None = parse failure / empty (keep full tree)."""
    m = re.search(r"<answer>(.*?)</answer>", answer_text, re.S)
    if not m:
        return None
    tuples = [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", m.group(1))]
    if not tuples:
        return None
    keep = []
    for s, e in ast.literal_eval(str(tuples)):
        keep.extend(range(s, e + 1))
    return keep


def focus_remove_lines(lines: list[str], keep: list[int]) -> list[str]:
    """LlmRetrieverUtils.remove_lines (keep_structure=False)."""
    keep = set(keep)
    out, i = [], 0
    while i < len(lines):
        if i + 1 in keep:
            out.append(lines[i])
            i += 1
        else:
            s = i
            while i < len(lines) and i + 1 not in keep:
                i += 1
            out.append(f"... pruned {i - s} lines ...")
    return out


# ------------------------------------------------------------------------------------------------ LCoW
def lcow_messages(domain_info: str, goal: str, history: str, observation: str) -> list[dict]:
    """lcow_iclr2025 webarena_src/prompt.py::format_rephrase_prompt (self-contextualization)."""
    sys_p = '''You are an agent tasked with extracting and refine a subset of the webpage's observations based on the content of the page and user instructions.
Perform the following tasks based on the provided [Information source], including user instructions, interaction history, and the AXTree observation at the current time step.
First, provide high-level reasoning for the next action by analyzing the provided information.
Second, extract relevant elements based on your high-level reasoning.
'''
    user = f'''[General instructions]
You are currently on the {domain_info} website.
Your task is to generate a "Reasoning" and a "Refined observation" based on the provided inputs.

First, review the "User instruction" and "History of interactions" and, then, generate the "Reasoning".
Analyze the progress made so far, and provide a rationale for the next steps needed to efficiently accomplish the user instruction on the {domain_info} website.

Second, refine the "AXTree observation at the current time step" into a "Refined observation".
Extract a subset of the AXTree observation (e.g., chart, table, menu items) that contains necessary information for completing the user instruction, and explain the extracted elements.
Ensure that the information on the elements (e.g., numeric element ID) is correctly included.

Please follow the format in the [Reasoning & Refinement example] carefully.

[Information source]
# User instruction
{goal}

# History of interactions
{history}

# AXTree observation at the current time step
{observation}

[Reasoning & Refinement example]
# Abstract example
Here is an abstract version of the answer, describing the content of each tag.
Make sure you follow this structure, but replace the content with your own answer:

<reasoning>
Think step by step. Based on the "User instruction," "History of interaction," and "AXTree observation at the current time step":
1. Provide a high-level description of the "AXTree observation at the current time step."
2. Based on the "User instruction" and "History of interaction," track your progress and provide your reasoning on the next action needed to accomplish the "User instruction."
</reasoning>

<extraction>
Based on your reasoning, identify the elements (e.g., links, buttons, static text, table row, chart) to focus on.
Then, explain the semantics and functionalities of each extracted element.
Ensure that:
You do not alter the structure of the AXTree observation.
You extract the element ID (id in [ ]) accurately without any errors.
When extracting chart or table, you must extract the entire chart or table to avoid any confusion or loss of information.
</extraction>
'''
    return [{"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {"role": "user", "content": [{"type": "text", "text": user}]}]


def lcow_extraction(text: str) -> str | None:
    m = re.search(r"<extraction>(.*?)(</extraction>|$)", text, re.S)
    return m.group(1).strip() if m and m.group(1).strip() else None

