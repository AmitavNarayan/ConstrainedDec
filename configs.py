from dataclasses import dataclass, asdict
from statistics import mean
import json
import os
import time
from datasets import load_dataset, concatenate_datasets
from constants import *
import math


@dataclass(frozen=True)
class LoraConfig:
    base_origin: str = "mlx"
    base_name: str = "Qwen3-4B-4bit-DWQ"
    train_paths: list[str] = None
    lr: float = 1e-4
    rank: int = 8
    scale: float = 20.0
    dropout: float = 0.0
    num_layers: int = -1
    keys: list[str] = None
    num_epochs: int = 1
    max_len: int = math.inf
    num_samples: int = math.inf
    idx: int = None

    def __post_init__(self):
        if self.idx is None:
            indices = [
                int(f.split("-")[-1]) for f in os.listdir(".") if "adapters" in f
            ]
            object.__setattr__(self, "idx", max(indices, default=-1) + 1)
        if self.keys is None:
            object.__setattr__(self, "keys", LORA_KEYS)

    @property
    def base_path(self) -> str:
        return ORIGINS[self.base_origin] + self.base_name

    @property
    def train_files(self) -> list[str]:
        return [os.path.join(LORA_DATA, f) for f in self.train_paths]

    @property
    def save_dirs(self):
        new_dir = os.path.join(LORA_ADAPTERS.format(idx=self.idx))
        weight_path = os.path.join(new_dir, "adapter_model.safetensors")
        config_path = os.path.join(new_dir, "adapter_config.json")
        lora_path = os.path.join(new_dir, "lora.json")
        os.makedirs(new_dir, exist_ok=True)
        return weight_path, config_path, lora_path


@dataclass(frozen=True)
class ModelConfig:
    name: str = None
    origin: str = None
    max_model_len: int = None
    gpu_mem_util: float = None
    num_gpus: int = 1
    lora: int = None
    thinking: bool = False

    @property
    def path(self) -> str:
        return ORIGINS[self.origin] + self.name

    @property
    def lora_path(self):
        return LORA_ADAPTERS.format(idx=self.lora)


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
        if self.answer_des is None:
            object.__setattr__(self, "answer_des", INFO[self.name]["answer_des"])

    @property
    def inst(self) -> str:
        return "".join(INST[msg] for msg in self.msgs)

    @property
    def qs(self) -> list[str]:
        info = INFO[self.name]
        ds = load_dataset(info["ds_name"], info["ds_type"], split=info["split"])
        if self.max_idx:
            ds = (
                ds.select(range(self.max_idx))
                if self.max_idx > 0
                else ds.select(range(len(ds) + self.max_idx, len(ds)))
            )
        return list(ds[info["q_col_name"]])

    def prompts(self) -> list[str]:
        return [
            self.inst.format(answer_des=self.answer_des, question=q) for q in self.qs
        ]


def save(m, dcs, gcs, inputs, outputs, save_dir: str):
    path = os.path.join(GEN_ROOT, save_dir)
    os.makedirs(path, exist_ok=True)
    indices = [
        int(f.removesuffix(".json").split("-")[-1])
        for f in os.listdir(path)
        if ".json" in f
    ]
    start = max(indices, default=-1) + 1

    for k, (dc, gc, i, o) in enumerate(zip(dcs, gcs, inputs, outputs, strict=True)):
        name = f"config-{start + k}.json"

        with open(os.path.join(path, name), "w") as f:
            json.dump(
                {
                    "Model Config": asdict(m),
                    "Data Config": asdict(dc),
                    "Generation Config": asdict(gc),
                },
                f,
                indent=INDENT,
            )

        with open(os.path.join(path, name.replace("config-", "io-")), "w") as f:
            json.dump(
                {
                    "Inputs": i,
                    "Outputs": o,
                },
                f,
                indent=INDENT,
            )
