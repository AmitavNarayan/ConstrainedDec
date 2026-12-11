from configs import *
from tyro.extras import subcommand_cli_from_dict


def gen(
    m: ModelConfig,
    gc: GenConfig = GenConfig(),
    prompts: tuple[str, ...] = ("task",),
    name: str = "gsm",
    max_val: int | None = None,
    save_dir: str = "",
):
    from generate import Generator

    gen = Generator(m)
    dcs = [PredConfig(p.split(","), name=name, max_idx=max_val) for p in prompts]
    gcs = [gc for _ in dcs]
    inputs, outputs = gen.generate([dc.prompts() for dc in dcs], gcs)
    save(m, dcs, gcs, inputs, outputs, save_dir)


def train(lc: LoraConfig):
    from mlx_lora import load_samples, train_lora, save_lora

    save_lora(lc, train_lora(lc, load_samples(lc)))


if __name__ == "__main__":
    subcommand_cli_from_dict({"gen": gen, "train": train})
