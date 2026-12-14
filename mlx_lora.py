import json, os, dataclasses, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optimizer
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from configs import LoraConfig
from mlx_lm.tuner.trainer import grad_checkpoint
import time
import random

VALID_FREQ = 5
VALID_NUM = 5
def load_samples(lc: LoraConfig):
    _, tokenizer = load(lc.base_path)
    samples = []
    for tf in lc.train_files:
        data = json.load(open(tf))
        num_taken = 0
        for i, o in list(zip(data["Inputs"], data["Outputs"])):
            x = mx.array(
                tokenizer.apply_chat_template(i + [{"role": "assistant", "content": o}])
            )
            if x.shape[0] > lc.max_len:
                continue
            samples.append((x, len(tokenizer.apply_chat_template(i, add_generation_prompt=True))))
            num_taken += 1
            if num_taken == lc.num_samples:
                break
    return samples


def train_lora(lc: LoraConfig, samples: list[mx.array]):

    base, _ = load(lc.base_path)
    base.freeze()
    linear_to_lora_layers(
        base,
        lc.num_layers,
        {"rank": lc.rank, "scale": lc.scale, "dropout": lc.dropout, "keys": lc.keys},
    )
    grad_checkpoint(base.layers[0])
    optim = optimizer.Adam(lc.lr)
    loss_fn = lambda m, x, p: nn.losses.cross_entropy(m(x[None, :-1]), x[None, 1:])[:, p - 1:].mean()
    loss_grad_fn = nn.value_and_grad(
        base, loss_fn
    )
    step = 0
    train_samples = samples[:-VALID_NUM]
    valid_samples = samples[VALID_NUM:]
    for e in range(lc.num_epochs):
        random.shuffle(train_samples)
        for sample, p in train_samples:
            time1 = time.perf_counter()
            loss, grad = loss_grad_fn(base, sample, p)
            optim.update(base, grad)
            mx.eval(base.parameters(), optim.state)
            mx.clear_cache()
            step += 1
            if step % VALID_FREQ == 1:
                base.eval()
                valid_loss = 0
                for s_v, p_v in valid_samples[-VALID_NUM:]:
                    valid_loss += loss_fn(base, s_v, p_v)
                mx.eval(valid_loss)
                valid_loss = valid_loss.item() / VALID_NUM
                base.train()
                print("Valid Loss", valid_loss)
                save_lora(lc, dict(tree_flatten(base.trainable_parameters())))
            print(step, loss.item())
    
    return weights


def save_lora(lc: LoraConfig, weights: dict):
    new_weights = {
        f"base_model.model.{key.replace(".lora_a", ".lora_A.weight").replace(".lora_b", ".lora_B.weight")}": val.transpose()
        for key, val in weights.items()
    }
    new_config = {
        "r": lc.rank,
        "lora_alpha": lc.rank * lc.scale,
        "target_modules": [x.split(".")[-1] for x in lc.keys],
    }
    weight_path, config_path, lora_path = lc.save_dirs
    mx.save_safetensors(weight_path, new_weights)
    json.dump(new_config, open(config_path, "w"))
    json.dump(dataclasses.asdict(lc), open(lora_path, "w"))


def load_lora(lc: LoraConfig):
    base, tokenizer = load(lc.base_path)
    base.freeze()
    linear_to_lora_layers(
        base,
        lc.num_layers,
        {"rank": lc.rank, "scale": lc.scale, "dropout": lc.dropout, "keys": lc.keys},
    )
    weights = mx.load(lc.save_dirs[0])
    weights = {
        key.replace(".lora_A.weight", ".lora_a").replace(".lora_B.weight", ".lora_b"): val.T
        for key, val in weights.items()
    }
    base.load_weights(list(weights.items()), strict=False)
    return base, tokenizer