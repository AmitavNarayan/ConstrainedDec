from configs import *
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from vllm.lora.request import LoRARequest
import random

MAX_SEED = 2**32 - 1


class Generator:
    def __init__(self, m: ModelConfig):
        self.llm = LLM(
            m.path,
            max_model_len=m.max_model_len,
            gpu_memory_utilization=m.gpu_mem_util,
            tensor_parallel_size=m.num_gpus,
            seed=random.randint(0, MAX_SEED),
            enable_lora=m.lora is not None,
        )
        self.lora = (
            LoRARequest(m.lora_path, m.lora + 1, m.lora_path)
            if m.lora is not None
            else None
        )
        self.chat = lambda inputs, params: self.llm.chat(
            inputs,
            sampling_params=params,
            lora_request=self.lora,
            chat_template_kwargs={"enable_thinking": m.thinking},
        )

    def generate(self, msg_contents: list[list[str]], gcs: list[GenConfig]):
        inputs = [[[{"role": "user", "content": c}] for c in mc] for mc in msg_contents]
        params = [
            SamplingParams(
                temperature=g.temp,
                max_tokens=g.max_tokens,
                structured_outputs=(
                    StructuredOutputsParams(regex=g.regex) if g.regex else None
                ),
            )
            for g in gcs
        ]
        flat_inputs = [msg for group in inputs for msg in group]
        flat_params = [
            p for p, mc in zip(params, msg_contents, strict=True) for _ in mc
        ]
        raw_outputs = [r.outputs[0].text for r in self.chat(flat_inputs, flat_params)]
        outputs, start = [], 0
        for mc in msg_contents:
            outputs.append(raw_outputs[start : start + len(mc)])
            start += len(mc)
        print(outputs)
        return inputs, outputs
