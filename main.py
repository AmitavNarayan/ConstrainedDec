import argparse
from configs import *
from generator import Generator


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", nargs="+", default=["task"])
    parser.add_argument("--max-val", type=int)
    parser.add_argument("--model-name", default="OLMo-2-1124-7B-Instruct")
    parser.add_argument("--model-origin", default="allen")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--name", default="gsm")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--gpu-mem-util", type=float, default=0.9)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--save-dir", default="")
    parser.add_argument("--lora", type=int)
    args = parser.parse_args()

    m = ModelConfig(
        origin=args.model_origin,
        name=args.model_name,
        max_model_len=args.max_model_len,
        num_gpus=args.num_gpus,
        gpu_mem_util=args.gpu_mem_util,
        lora=args.lora
    )

    gen = Generator(m)
    dcs = [
        PredConfig(p.split(","), name=args.name, max_idx=args.max_val)
        for p in args.prompts
    ]
    gcs = [GenConfig(max_tokens=args.max_tokens, temp=args.temp) for _ in dcs]
    inputs, outputs = gen.generate([dc.prompts() for dc in dcs], gcs)
    save(m, dcs, gcs, inputs, outputs, args.save_dir)