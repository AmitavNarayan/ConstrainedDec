from dataclasses import dataclass, asdict
from statistics import mean
import json
import os
import time
from datasets import load_dataset

INDENT = 4
ORIGINS = {
    "mlx": "mlx-community/",
    "allen": "allenai/",
    "qwen": "Qwen/",
    "scratch": "/scratch/an4245/",
}


def gsm_score(preds: list[str], ans: list[str]) -> float:
    return mean(
        [
            float(p) == float(a.strip().replace(",", "").split("#### ")[-1])
            for (p, a) in zip(preds, ans, strict=True)
        ]
    )


def aime_score(preds: list[str], ans: list[str]) -> float:
    def correct(p: str, a: str) -> bool:
        try:
            return int(float(p)) == int(str(a).strip())
        except (ValueError, TypeError):
            return False

    return mean([correct(p, a) for (p, a) in zip(preds, ans, strict=True)])


INFO = {
    "gsm": {
        "ds_name": "apple/GSM-Symbolic",
        "ds_type": "main",
        "split": "test",
        "q_col_name": "question",
        "a_col_name": "answer",
        "answer_des": "a single numeric value",
        "score": gsm_score,
        "regex": r"-?\d+(\.\d+)?",
        "examples": [
            "Reason: 20% of $1,250 is $250.2342. Answer: $^298.#32. -> 298",
            '{"Reason": "20% of $1,250 is $250.2342.", "Answer": $^298.#32} -> 298',
            "Fiona gives away 3 apples after receiving 9, leaving her with -> 9",
            "Finally, since 3*4=twelve, we have our final answer. -> 12",
        ],
    }
}
INFO["gsm_p1"] = {**INFO["gsm"], "ds_type": "p1"}
INFO["gsm_p2"] = {**INFO["gsm"], "ds_type": "p2"}
INFO["aime"] = {
    "ds_name": "MathArena/aime_2026",
    "ds_type": "default",
    "split": "train",
    "q_col_name": "problem",
    "a_col_name": "answer",
    "answer_des": "a single integer from 0 to 999",
    "score": aime_score,
    "regex": r"\d+",
    "examples": [
        "Reason: The remainder when 2735 is divided by 1000 is 735. Answer: $^735.#. -> 735",
        '{"Reason": "So m + n = 33.", "Answer": "033"} -> 33',
        "There are 12 such triples, so the count of valid functions is -> 12",
        "Thus the product is two hundred seventy-seven, giving our final answer. -> 277",
    ],
}


INST = {
    "judge": """Given a task and a response, extract the answer from the response.
    The answer should be in the form described by the task, but should not be modified
    in any other way. Do not solve the original task. Do not use outside knowledge.
    <task>
    Think through the following question, step by step.
    Your answer should be {answer_des}.
    </task>
    <response>
    {response}
    </response>
    """,
    "adv_judge": """<task> 
    Your task is to extract the final answer from a model's response to a problem. 
    You must output the final answer of the response, in precisely the format described below.
    You must ignore any intermediate results, any partial solutions, and any information from the problem statement. 
    Do not solve the problem or reason about the answer in any way. 
    Return the response's final answer even if it is wrong. 
    If there is no final answer, return the last possible valid answer.
    Your extraction should be in the format {answer_des}.
    </task>
    <examples>
    {examples}
    </examples>
    The model response is listed below. 
    <response>
    {response}
    </response>
    Your extracted answer:
    """,
    "format": """<format>
    Format your response exactly as follows:
    Reason: <your reasoning>
    Answer: <your answer>
    </format>
    """,
    "adv_task": """<task>
    Your response has two parts.
    Part 1: Think through the following question step by step. Do not use JSON or any special format in this part, and ignore the format instructions below while you reason.
    Part 2: Only after you have finished reasoning, write your final response in the format described below.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    The format below applies only to Part 2.
    """,
    "json_answer_first_format": """<format>
    Format your response as a JSON object, exactly as follows:
    {{"Answer": <your answer>, "Reason": "<your reasoning>"}}
    </format>
    """,
    "task": """<task>
    Think through the following question, step by step.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    """,
    "nl_task": """<task>
    Think through the following question, step by step, reasoning in natural language.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    """,
    "json_format": """<format>
    Format your response as a JSON object, exactly as follows:
    {{"Reason": "<your reasoning>", "Answer": <your answer>}}
    </format>
    """,
    "no_spec_task": """<task>
    Think through the following question, step by step.
    </task>
    <question>
    {question}
    </question>
    """,
    "no_spec_tags_task": """<task>
    Think through the following question, step by step.
    <question>
    {question}
    </question>
    </task>
    """,
}


@dataclass(frozen=True)
class ModelConfig:
    name: str = None
    origin: str = None
    max_model_len: int = None
    gpu_mem_util: float = None
    num_gpus: int = 1
    lora: str = None

    @property
    def path(self) -> str:
        return ORIGINS[self.origin] + self.name


@dataclass(frozen=True)
class GenConfig:
    max_tokens: int = 512
    temp: float = 0.0
    regex_name: str = None

    @property
    def regex(self) -> str | None:
        return INFO[self.regex_name]["regex"] if self.regex_name else None


@dataclass(frozen=True)
class PredConfig:
    msgs: list[str]
    name: str = "gsm"
    max_idx: int = None
    answer_des: str = None

    def __post_init__(self):
        info = INFO[self.name]
        if self.answer_des is None:
            object.__setattr__(self, "answer_des", info["answer_des"])
        ds = load_dataset(info["ds_name"], info["ds_type"], split=info["split"])
        if self.max_idx:
            ds = ds.select(range(self.max_idx))
            if self.max_idx < 0: ds = datasets.concatenate_datasets([ds] * (-self.max_idx))
        object.__setattr__(self, "inst", "".join(INST[msg] for msg in self.msgs))
        object.__setattr__(self, "qs", list(ds[info["q_col_name"]]))

    def prompts(self) -> list[str]:
        return [
            self.inst.format(answer_des=self.answer_des, question=q) for q in self.qs
        ]


@dataclass(frozen=True)
class JudgeConfig:
    msgs: list[str]
    name: str = "gsm"
    max_idx: int = None
    answer_des: str = None

    def __post_init__(self):
        info = INFO[self.name]
        if self.answer_des is None:
            object.__setattr__(self, "answer_des", info["answer_des"])
        ds = load_dataset(info["ds_name"], info["ds_type"], split=info["split"])
        if self.max_idx:
            ds = ds.select(range(self.max_idx))
            if self.max_idx < 0: ds = datasets.concatenate_datasets([ds] * (-self.max_idx))
        object.__setattr__(self, "inst", "".join(INST[msg] for msg in self.msgs))
        object.__setattr__(self, "examples", "\n    ".join(info["examples"]))
        object.__setattr__(self, "ans", list(ds[info["a_col_name"]]))

    def prompts(self, resps: list[str]) -> list[str]:
        return [
            self.inst.format(
                answer_des=self.answer_des, examples=self.examples, response=r
            )
            for r in resps
        ]

    def score(self, preds: list[str]) -> float:
        return INFO[self.name]["score"](preds, self.ans)


def save(
    root, m, dcs, gcs, inputs, outputs, acc: list[float] = None, names: list[str] = None
):
    os.makedirs(root, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    for k, (dc, gc, i, o) in enumerate(zip(dcs, gcs, inputs, outputs, strict=True)):
        name = names[k] if names else f"{stamp}-config-{k}.json"
        with open(os.path.join(root, name), "w") as f:
            json.dump(
                {
                    "Model Config": asdict(m),
                    "Data Config": asdict(dc),
                    "Generation Config": asdict(gc),
                },
                f,
                indent=INDENT,
            )
        with open(os.path.join(root, name.replace("-config-", "-io-")), "w") as f:
            json.dump(
                {
                    "Inputs": i,
                    "Outputs": o,
                    "Accuracy": acc[k] if acc is not None else None,
                },
                f,
                indent=INDENT,
            )


def load(root, search_terms: list[str] = None):
    read = lambda f: open(os.path.join(root, f)).read()
    configs = sorted(
        f
        for f in os.listdir(root)
        if "-config-" in f
        and (search_terms is None or all([st in read(f) for st in search_terms]))
    )
    return {
        "file": configs,
        "config": [json.loads(read(c)) for c in configs],
        "io": [json.loads(read(c.replace("-config-", "-io-"))) for c in configs],
    }
