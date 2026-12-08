import argparse
from generate.configs import *
from generate.generator import Generator

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", nargs="+", default=["task"])
    parser.add_argument("--max-val", type=int)
    parser.add_argument("--model-name", default="OLMo-2-1124-7B-Instruct")
    parser.add_argument("--model-origin", default="allen")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--name", default="gsm")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--gpu-mem-util", type=float, default=0.9)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--save-dir", default="")
    args = parser.parse_args()


    mc = ModelConfig(
        origin=args.model_origin,
        name=args.model_name,
        max_model_len=args.max_model_len,
        num_gpus=args.num_gpus,
        gpu_mem_util=args.gpu_mem_util,
    )
    pcs = [
        PredConfig(p.split(","), name=args.name, max_idx=args.max_val)
        for p in args.prompts
    ]
    gen = Generator(mc)

    gcs = [GenConfig(max_tokens=args.max_tokens, temp=args.temp) for _ in pcs]
    inputs, outputs = gen.generate([pc.prompts() for pc in pcs], gcs)

    save(mc, pcs, gcs, inputs, outputs, args.save_dir)