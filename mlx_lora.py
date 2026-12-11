import json, os, dataclasses, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optimizer
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from configs import LoraConfig
from mlx_lm.tuner.trainer import grad_checkpoint
import time
import random

def load_data(lc: LoraConfig):
    _, tokenizer = load(lc.base_path)
    samples = []
    for tf in lc.train_files:
        data = json.load(open(tf))
        num_taken = 0
        for i, o in list(zip(data["Inputs"], data["Outputs"])):
            x = mx.array(tokenizer.apply_chat_template(i + [{"role": "assistant", "content": o}]))
            if x.shape[0] > lc.max_len: continue
            samples.append(x)
            num_taken += 1
            if num_taken == lc.num_samples: break
    return samples

def train_lora(lc: LoraConfig, data: list[mx.array]):

    base, _ = load(lc.base_path)
    base.freeze()
    linear_to_lora_layers(base, lc.num_layers, {"rank": lc.rank, "scale": lc.scale, "dropout": lc.dropout, "keys": lc.keys})
    grad_checkpoint(base.layers[0])
    optim = optimizer.Adam(lc.lr)
    loss_grad_fn = nn.value_and_grad(base, lambda m, x: nn.losses.cross_entropy(m(x[None, :-1]), x[None, 1:]).mean())
    step = 0
    for e in range(lc.num_epochs):
        for sample in data:
            loss, grad = loss_grad_fn(base, sample)
            optim.update(base, grad)
            mx.eval(base.parameters(), optim.state)
            mx.clear_cache()
            step +=1 
            print(step, loss.item())
    weights = dict(tree_flatten(base.trainable_parameters()))
    return weights

def save_lora(lc: LoraConfig, weights: dict):
    new_weights = {f"base_model.model.{key.replace(".lora_a", ".lora_A.weight").replace(".lora_b", ".lora_B.weight")}": 
                    val.transpose()
                    for key, val in weights.items()}
    new_config = {
                "r": lc.rank,
                "lora_alpha": lc.rank * lc.scale,
                "target_modules": [x.split(".")[-1] for x in lc.keys]
                }
    weight_path, config_path, lora_path = lc.save_dirs
    mx.save_safetensors(weight_path, new_weights)
    json.dump(new_config, open(config_path, "w"))
    json.dump(dataclasses.asdict(lc), open(lora_path, "w"))

    
if __name__ == "__main__":
    lc = LoraConfig(train_paths=["first.json"], max_len=8192, num_samples=1, lr=1e-5)
    data = load_data(lc)
    weights = train_lora(lc, data)
    save_lora(lc, weights)