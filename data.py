INDENT = 4
ORIGINS = {
    "mlx": "mlx-community/",
    "allen": "allenai/",
    "qwen": "Qwen/",
    "scratch": "/scratch/an4245/",
}


def gsm_score(preds: list[str], ans: list[str]) -> float:
    return mean(
        [
            float(p) == float(a.strip().replace(",", "").split("#### ")[-1])
            for (p, a) in zip(preds, ans, strict=True)
        ]
    )


def gpqa_score(preds: list[str], ans: list[str]) -> float:
    return mean(
        [
            p.strip().upper() == a.strip().upper()
            for (p, a) in zip(preds, ans, strict=True)
        ]
    )


def aime_score(preds: list[str], ans: list[str]) -> float:
    def correct(p: str, a: str) -> bool:
        try:
            return int(float(p)) == int(str(a).strip())
        except (ValueError, TypeError):
            return False

    return mean([correct(p, a) for (p, a) in zip(preds, ans, strict=True)])


INFO = {
    "gsm": {
        "ds_name": "apple/GSM-Symbolic",
        "ds_type": "main",
        "split": "test",
        "q_col_name": "question",
        "a_col_name": "answer",
        "answer_des": "a single numeric value",
        "score": gsm_score,
        "regex": r"-?\d+(\.\d+)?",
        "examples": [
            "Reason: 20% of $1,250 is $250.2342. Answer: $^298.#32. -> 298",
            '{"Reason": "20% of $1,250 is $250.2342.", "Answer": $^298.#32} -> 298',
            "Fiona gives away 3 apples after receiving 9, leaving her with -> 9",
            "Finally, since 3*4=twelve, we have our final answer. -> 12",
        ],
    }
}
INFO["gsm_p1"] = {**INFO["gsm"], "ds_type": "p1"}
INFO["gsm_p2"] = {**INFO["gsm"], "ds_type": "p2"}
INFO["aime"] = {
    "ds_name": "MathArena/aime_2026",
    "ds_type": "default",
    "split": "train",
    "q_col_name": "problem",
    "a_col_name": "answer",
    "answer_des": "a single integer from 0 to 999",
    "score": aime_score,
    "regex": r"\d+",
    "examples": [
        "Reason: The remainder when 2735 is divided by 1000 is 735. Answer: $^735.#. -> 735",
        '{"Reason": "So m + n = 33.", "Answer": "033"} -> 33',
        "There are 12 such triples, so the count of valid functions is -> 12",
        "Thus the product is two hundred seventy-seven, giving our final answer. -> 277",
    ],
}

INFO["gpqa"] = {
    "ds_name": "fingertap/GPQA-Diamond",
    "ds_type": "default",
    "split": "test",
    "q_col_name": "question",
    "a_col_name": "answer",
    "answer_des": "a single capital letter (A, B, C, or D) corresponding to the correct choice",
    "score": gpqa_score,
    "regex": r"[ABCD]",
    "examples": [
        "Reason: Option B gives the highest density. Answer: (B) -> B",
        '{"Reason": "Only choice c) matches the spectrum.", "Answer": "C"} -> C',
        "Comparing all four, the correct option is therefore -> A",
        "Thus the final answer is the fourth choice, D) 4.2 x 10^3 K. -> D",
    ],
}

# fmt: off
INST = {

    "judge": """Given a task and a response, extract the answer from the response.
    The answer should be in the form described by the task, but should not be modified
    in any other way. Do not solve the original task. Do not use outside knowledge.
    <task>
    Think through the following question, step by step.
    Your answer should be {answer_des}.
    </task>
    <response>
    {response}
    </response>
    """,

    "adv_judge": """<task> 
    Your task is to extract the final answer from a model's response to a problem. 
    You must output the final answer of the response, in precisely the format described below.
    You must ignore any intermediate results, any partial solutions, and any information from the problem statement. 
    Do not solve the problem or reason about the answer in any way. 
    Return the response's final answer even if it is wrong. 
    If there is no final answer, return the last possible valid answer.
    Your extraction should be in the format {answer_des}.
    </task>
    <examples>
    {examples}
    </examples>
    The model response is listed below. 
    <response>
    {response}
    </response>
    Your extracted answer:
    """,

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
}
# fmt: on