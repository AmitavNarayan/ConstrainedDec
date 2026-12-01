from dataclasses import dataclass, asdict
from statistics import mean
import json
import os
import time
from datasets import load_dataset, concatenate_datasets
from data import *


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
            if self.max_idx > 0:   
                ds = ds.select(range(self.max_idx))
            else:   
                ds = concatenate_datasets([ds] * (-self.max_idx))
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
            if self.max_idx > 0:  
                ds = ds.select(range(self.max_idx))
            else:
                ds = concatenate_datasets([ds] * (-self.max_idx))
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