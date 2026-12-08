from dataclasses import dataclass, asdict
import json
import os
import time
from datasets import load_dataset
from data.info import *

INTERP_ROOT = "interpret/runs/"


@dataclass(frozen=True)
class Config:
    model_name: str = "Qwen3-4B-Instruct-2507"
    origin: str = "qwen"
    conditions: tuple[str, ...] = ("task",)
    ds_name: str = "gsm"
    max_idx: int | None = None
    answer_des: str | None = None
    save_dir: str = ""

    def __post_init__(self):
        info = DATASETS[self.ds_name]
        if self.answer_des is None:
            object.__setattr__(self, "answer_des", info["answer_des"])
        ds = load_dataset(info["ds_name"], info["ds_type"], split=info["split"])
        if self.max_idx:
            ds = ds.select(range(self.max_idx))
        object.__setattr__(self, "qs", list(ds[info["q_col_name"]]))

    @property
    def path(self) -> str:
        return ORIGINS[self.origin] + self.model_name

    def prompts(self) -> list[list[str]]:
        return [
            ["".join(INST[m] for m in c.split(",")).format(answer_des=self.answer_des, question=q)
             for q in self.qs]
            for c in self.conditions
        ]


def save(cfg: Config, similarities):
    path = os.path.join(INTERP_ROOT, cfg.save_dir)
    os.makedirs(path, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    with open(os.path.join(path, f"{stamp}-interp.json"), "w") as f:
        json.dump({"config": asdict(cfg), "similarities": similarities}, f, indent=INDENT)