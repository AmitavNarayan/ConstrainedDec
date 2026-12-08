from interpret.configs import Config
import mlx_lm
import interpret.mlxterp as mlxterp
import torch
import torch.nn.functional as F

DEVICE = "mps"
COMPUTE_DTYPE = torch.float32


class MLXInterpreter:
    def __init__(self, m: Config):
        closed_model, self.tokenizer = mlx_lm.load(m.path)
        self.model = mlxterp.InterpretableModel(closed_model, tokenizer=self.tokenizer)
        self.num_layers = len(self.model.model.layers)

    def interpret(self, msg_contents: list[list[str]]):
        acts = [[] for _ in msg_contents]
        for i, content in enumerate(msg_contents):
            for c in content:
                msgs = [[{"role": "user", "content": c}]]
                prompts = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                with self.model.trace(prompts) as trace:
                    lengths = torch.tensor(
                        [len(self.tokenizer.encode(p)) for p in prompts], device=DEVICE
                    )
                    acts[i].append(torch.stack(
                        [
                            torch.tensor(
                                trace.activations[f"model.model.layers.{x}"],
                                device=DEVICE,
                                dtype=COMPUTE_DTYPE,
                            )[torch.arange(len(lengths), device=DEVICE), lengths - 1]
                            for x in range(self.num_layers)
                        ]
                    ))
            acts[i] = torch.cat(acts[i], dim=1)
        similarities = {}
        layer_means = torch.stack([x.mean(dim=1) for x in acts]).mean(dim=0)
        for i, a in enumerate(acts):
            for j, b in enumerate(acts):
                if i < j:
                    similarities[str((i, j))] = []
                    for l in range(self.num_layers):
                        centered_a, centered_b = (
                            a[l] - layer_means[l],
                            b[l] - layer_means[l],
                        )
                        similarities[str((i, j))].append(
                            F.cosine_similarity(centered_a, centered_b).tolist()
                        )

        return similarities