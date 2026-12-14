INDENT = 4
ORIGINS = {
    "mlx": "mlx-community/",
    "allen": "allenai/",
    "qwen": "Qwen/",
    "scratch": "/scratch/an4245/",
}
GEN_ROOT = "runs"
LORA_DATA = "train_data"
LORA_ADAPTERS = "adapters-{idx}"
LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

INFO = {
    "gsm": {
        "ds_path": "apple/GSM-Symbolic",
        "ds_type": "main",
        "split": "test",
        "q_col_name": "question",
        "answer_des": "a single numeric value",
        "regex": r"-?\d+(\.\d+)?",
    }
}
INFO["gsm_p1"] = {**INFO["gsm"], "ds_type": "p1"}
INFO["gsm_p2"] = {**INFO["gsm"], "ds_type": "p2"}
INFO["my_math"] = {
    "ds_path": "data/my_math",
    "ds_type": None,
    "split": "train",
    "q_col_name": "question",
    "answer_des": "a single exact value: an integer, or a simplified expression such as a fraction or radical",
    "regex": None,
}

INFO["cfe"] = {
    "ds_path": "cfe",
    "ds_type": None,
    "split": "train",
    "q_col_name": "question",
    "answer_des": "the final value of each quantity the question asks for",
    "regex": None,
}

INFO["gpqa"] = {
    "ds_path": "fingertap/GPQA-Diamond",
    "ds_type": "default",
    "split": "test",
    "q_col_name": "question",
    "answer_des": "a single capital letter (A, B, C, or D) corresponding to the correct choice",
    "regex": r"[ABCD]",
}
INFO["general365"] = {
    "ds_path": "meituan-longcat/General365_Public",
    "ds_type": "default",
    "split": "test",
    "q_col_name": "question",
    "answer_des": "a single final answer: a number, the letter(s) of the correct option(s), or a short text answer",
    "regex": None,
}

# fmt: off
INST = {


    "task": """<task>
    Think through the following question, step by step.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    """,

    "one_prompt": 
    """The following template is a guide to help you structure your thinking; your thinking should be in the style
    described by the template, and your final answer should be {answer_des}.
    {{
      "solveId": "s_<any 5 digits>",
      "trace": {{
        "step-1": {{
          "ops": [
            ["work", "<calculation or argument>", []]
            ["claim", "<what this step establishes>", {{"conf": <number 0-1>, "flags": ["<tag or null>", null]}}],
            
          ],
          "meta": {{"tags": {{"uses.given": <true or false>, "verified-by": {{"method": "<how you checked it, or null>"}}}}}}
        }},
        "step-2": {{ ... same structure as step-1 ... }}
        "step-3": {{ ... same structure as step-1 and step-2 ... }}
      }},
      "Answer": <your answer>
    }}
    Making sure you use the template to structure your thinking, answer the following question. 
    {question}
    """,

    "sample_format": """<format>
    Format your response as a single JSON object with exactly this structure:
    {{
        " properties ": {{
        " reasoning ": {{
        " description ": " Step - by - step reasoning
        to solve the problem " ,
        " type ": " string "
        }} ,
        " answer ": {{
        " description ": " Final answer to the
        problem " ,
        " type ": " string "
        }}
        }} ,
        " required ": [" reasoning " , " answer "] ,
        " type ": " object "
    }}
    </format>""",

    "json_format": """<format>
        Format your response as a single JSON object with exactly this structure:
        {{
        "solveId": "s_<any 5 digits>",
        "trace": {{
            "step-1": {{
            "ops": [
                ["work", "<calculation or argument>", []]
                ["claim", "<what this step establishes>", {{"conf": <number 0-1>, "flags": ["<tag or null>", null]}}],
            ],
            "meta": {{"tags": {{"uses.given": <true or false>, "verified-by": {{"method": "<how you checked it, or null>"}}}}}}
            }},
            "step-2": {{ ... same structure as step-1 ... }}
        }},
        "Answer": <your answer>
        }}
        Add one "step-N" entry per reasoning step, numbered consecutively.
        </format>
        """,

    "reasoning_format": """<format>
        Format your response as a single JSON object with exactly this structure:
        {{
        "task": "<mathematical question>",
        "analysis": {{
            "objective": "<what must be solved>",
            "knowns": ["<given quantities or conditions>"],
            "unknowns": ["<quantities to determine>"],
            "constraints": ["<relevant mathematical restrictions>"]
        }},
        "workbench": [
            {{
            "rule": "<mathematical rule or insight being applied>",
            "transformation": "<how the current expression or problem changes>",
            "intermediate_state": "<state of the problem after this transformation>"
            }}
        ],
        "consistency_check": {{
            "applicable": <true or false>,
            "test": "<substitution, alternative derivation, or other check>",
            "outcome": "<result of the check>"
        }},
        "Answer": "<final answer>"
        }}
        Use one workbench entry for each meaningful mathematical transformation.
        Order entries according to the actual solution process.
        Include sufficient intermediate states to make the derivation reproducible.
        Only include constraints that are relevant to the problem.
        If an independent verification is not possible, explain why in consistency_check.
        </format>
        """,

    
}
# fmt: on
