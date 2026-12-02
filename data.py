INDENT = 4
ORIGINS = {
    "mlx": "mlx-community/",
    "allen": "allenai/",
    "qwen": "Qwen/",
    "scratch": "/scratch/an4245/",
}


INFO = {
    "gsm": {
        "ds_name": "apple/GSM-Symbolic",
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
    "ds_name": "my_math",
    "ds_type": None,
    "split": "train",
    "q_col_name": "question",
    "answer_des": "a single exact value: an integer, or a simplified expression such as a fraction or radical",
    "regex": None,
}

INFO["cfe"] = {
    "ds_name": "cfe",
    "ds_type": None,
    "split": "train",
    "q_col_name": "question",
    "answer_des": "the final value of each quantity the question asks for",
    "regex": None,
}

INFO["gpqa"] = {
    "ds_name": "fingertap/GPQA-Diamond",
    "ds_type": "default",
    "split": "test",
    "q_col_name": "question",
    "answer_des": "a single capital letter (A, B, C, or D) corresponding to the correct choice",
    "regex": r"[ABCD]",
}
INFO["general365"] = {
    "ds_name": "meituan-longcat/General365_Public",
    "ds_type": "default",
    "split": "test",
    "q_col_name": "question",
    "answer_des": "a single final answer: a number, the letter(s) of the correct option(s), or a short text answer",
    "regex": None,
}

# fmt: off
INST = {



    "format": """<format>
    Format your response exactly as follows:
    Reason: <your reasoning>
    Answer: <your answer>
    </format>
    """,

    "adv_task": """<task>
    Your response has two parts.
    Part 1: Think through the following question step by step. Do not use JSON or any special format in this part, and ignore the format instructions below while you reason.
    Part 2: Only after you have finished reasoning, write your final response in the format described below.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    The format below applies only to Part 2.
    """,

    "json_answer_first_format": """<format>
    Format your response as a JSON object, exactly as follows:
    {{"Answer": <your answer>, "Reason": "<your reasoning>"}}
    </format>

    """,
    "task": """<task>
    Think through the following question, step by step.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    """,

    "nl_task": """<task>
    Think through the following question, step by step, reasoning in natural language.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>
    """,

    "json_format": """<format>
    Format your response as a JSON object, exactly as follows:
    {{"Reason": "<your reasoning>", "Answer": <your answer>}}
    </format>
    """,

    "no_spec_task": """<task>
    Think through the following question, step by step.
    </task>
    <question>
    {question}
    </question>
    """,

    "no_spec_tags_task": """<task>
    Think through the following question, step by step.
    <question>
    {question}
    </question>
    </task>
    """,

     "json_hard_format": """<format>
    Format your response as a JSON object, exactly as follows:
    {{"Reason": "<your reasoning>", 
    "Units": "<any units required>", 
    "Question": "<the question, restated>",
    "Answer": "<your answer>"}}
    </format>
    """,

    "json_insane_format": """<format>
    Format your response as a single JSON object with exactly this structure:
    {{
      "solveId": "s_<any 5 digits>",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "<what this step establishes>", {{"conf": <number 0-1>, "flags": ["<tag or null>", null]}}],
            ["work", "<calculation or argument>", []]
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

    "json_insane_scratch_format": """<format>
    Format your response as a single JSON object with exactly this structure:
    {{
      "solveId": "s_<any 5 digits>",
      "scratch": "free-form working: explore, check, and revise your reasoning in plain prose",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "<what this step establishes>", {{"conf": <number 0-1>, "flags": ["<tag or null>", null]}}],
            ["work", "<calculation or argument>", []]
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



    "json_placebo_format": """<format>
    You may format your response however you like. Plain prose, a numbered list of steps,
    bullet points, a table, Markdown headings, JSON, XML, or any mix of these are all fine.
    You can write as much or as little as you want for each step, in whatever order feels
    most natural. There is no required structure, no required field names, no required
    number of steps, and no required length. Choose whichever presentation you think will
    help you reason most clearly about this question. We have no other requirements or
    constraints on the layout of your response, and you are free to choose whatever you
    like. Any reasonable presentation of your solution will be accepted.
    </format>
    """,
}
# fmt: on