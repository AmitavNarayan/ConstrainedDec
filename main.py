import argparse
import os
import time
from configs import *
from generator import Generator

DIRS = {"home": "runs/", "hpc": "/scratch/an4245/runs"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="home", choices=DIRS)
    parser.add_argument("--prompts", nargs="+", default=["task"])
    parser.add_argument("--max-val", type=int)
    parser.add_argument("--model-name", default="OLMo-2-1124-7B-Instruct")
    parser.add_argument("--model-origin", default="allen")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--name", default="gsm")
    parser.add_argument("--search-terms", nargs="+")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--gpu-mem-util", type=float)
    args = parser.parse_args()

    args.max_tokens = 16384
    args.max_model_len = 20000
    args.prompts = ["task", "task,json_format", "adv_task,json_format"]
    args.model_name = "Qwen3-4B-Instruct-2507-4bit"
    args.model_origin = "mlx"
    args.dir = "hpc"
    args.name = "aime"

    root = DIRS[args.dir]
    m = ModelConfig(
        origin=args.model_origin,
        name=args.model_name,
        max_model_len=args.max_model_len,
        num_gpus=args.num_gpus,
        gpu_mem_util=args.gpu_mem_util,
    )

    gen = Generator(m)
    if args.judge:
        res = load(root, search_terms=args.search_terms)
        msgs = args.prompts[0].split(",")
        dcs = [
            JudgeConfig(
                msgs,
                **{k: c["Data Config"][k] for k in ("name", "max_idx", "answer_des")},
            )
            for c in res["config"]
        ]
        gcs = [
            GenConfig(
                regex_name=dc.name,
                max_tokens=args.max_tokens,
            )
            for dc in dcs
        ]
        inputs, outputs = gen.generate(
            [dc.prompts(io["Outputs"]) for dc, io in zip(dcs, res["io"], strict=True)],
            gcs,
        )
        acc = [dc.score(o) for dc, o in zip(dcs, outputs, strict=True)]
        save(
            os.path.join(root, "judged", time.strftime("%Y-%m-%d_%H-%M-%S")),
            m,
            dcs,
            gcs,
            inputs,
            outputs,
            acc,
            names=res["file"],
        )
    else:
        dcs = [
            PredConfig(p.split(","), name=args.name, max_idx=args.max_val)
            for p in args.prompts
        ]
        gcs = [GenConfig(max_tokens=args.max_tokens) for _ in dcs]
        inputs, outputs = gen.generate([dc.prompts() for dc in dcs], gcs)
        save(root, m, dcs, gcs, inputs, outputs)
