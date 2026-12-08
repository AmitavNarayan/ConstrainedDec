from interpret.configs import Config
from nnsight import TransformersModel
import torch
import torch.nn.functional as F

DEVICE = "cuda"
MODEL_DTYPE = torch.bfloat16
COMPUTE_DTYPE = torch.float32


class CUDAInterpreter:
    def __init__(self, m: Config):
        self.model = TransformersModel(m.path, dispatch=True, device=DEVICE, dtype=MODEL_DTYPE)
        self.tokenizer = self.model.tokenizer
        self.num_layers = len(self.model.model.layers)

    @torch.no_grad()
    def interpret(self, msg_contents: list[list[str]]):
        acts = [[] for _ in msg_contents]
        for i, content in enumerate(msg_contents):
            msgs = [[{"role": "user", "content": c}] for c in content]
            prompts = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            with self.model.trace(prompts) as trace:
                saved = [
                    (self.model.model.layers[x].output[:, -1])
                    .to(dtype=COMPUTE_DTYPE)
                    .save()
                    for x in range(self.num_layers)
                ]
            acts[i] = torch.stack(saved)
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