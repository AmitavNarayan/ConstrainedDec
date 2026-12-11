from generate.configs import *
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
import random

MAX_SEED = 2**32 - 1
STOP = ["</response>", "</example_response>", "<example_question>", "<task>"] 

class Generator:
    def __init__(self, m: ModelConfig):

        self.llm = LLM(
            m.path,
            max_model_len=m.max_model_len,
            gpu_memory_utilization=m.gpu_mem_util,
            tensor_parallel_size=m.num_gpus,
            seed=random.randint(0, MAX_SEED),
        )

    def generate(self, msg_contents: list[list[str]], gcs: list[GenConfig]):
        inputs = [[[{"role": "user", "content": c}] for c in mc] for mc in msg_contents]
        outputs = []
        for mc, inp, g in zip(msg_contents, inputs, gcs, strict=True):  # CHANGED: one vLLM call per condition
            raw = mc[0].endswith("<response>\n")  # CHANGED: only base_* conditions end with an open <response>
            params = SamplingParams(
                temperature=g.temp,
                max_tokens=g.max_tokens,
                structured_outputs=(
                    StructuredOutputsParams(regex=g.regex) if g.regex else None
                ),
                stop=STOP if raw else None,  # CHANGED
            )
            results = self.llm.generate(mc, params) if raw else self.llm.chat(inp, sampling_params=params)  # CHANGED: raw text, no chat template
            outputs.append([r.outputs[0].text for r in results])
        return inputs, outputs