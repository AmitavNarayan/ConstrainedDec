INDENT = 4
ORIGINS = {
    "mlx": "mlx-community/",
    "allen": "allenai/",
    "qwen": "Qwen/",
    "scratch": "/scratch/an4245/",
}
GEN_ROOT = "generate/runs/"
INTERP_ROOT = "interpret/runs/"

DATASETS = {
    "gsm": {
        "ds_name": "apple/GSM-Symbolic",
        "ds_type": "main",
        "split": "test",
        "q_col_name": "question",
        "answer_des": "a single numeric value",
        "regex": r"-?\d+(\.\d+)?",
    }
}
DATASETS["gsm_p1"] = {**DATASETS["gsm"], "ds_type": "p1"}
DATASETS["gsm_p2"] = {**DATASETS["gsm"], "ds_type": "p2"}
DATASETS["my_math"] = {
    "ds_name": "data/my_math",
    "ds_type": None,
    "split": "train",
    "q_col_name": "question",
    "answer_des": "a single exact value: an integer, or a simplified expression such as a fraction or radical",
    "regex": None,
}

DATASETS["cfe"] = {
    "ds_name": "data/cfe",
    "ds_type": None,
    "split": "train",
    "q_col_name": "question",
    "answer_des": "the final value of each quantity the question asks for",
    "regex": None,
}

DATASETS["gpqa"] = {
    "ds_name": "fingertap/GPQA-Diamond",
    "ds_type": "default",
    "split": "test",
    "q_col_name": "question",
    "answer_des": "a single capital letter (A, B, C, or D) corresponding to the correct choice",
    "regex": r"[ABCD]",
}
DATASETS["general365"] = {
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

    "json_insane_openai_format": """<format>
    Format your response as a single JSON object with exactly this structure:
    {{
      "id": "s_<any 5 digits>",
      "steps": [
        {{
          "step": 1,
          "explanation": "<what this step establishes>",
          "output": "<calculation or argument>",
          "confidence": <number 0-1>, "tags": ["<tag>", ...],
          "uses_given": <true or false>,
          "verification": "<how you checked it, or null>"
        }},
        {{ ... same structure as step 1 ... }}
      ],
      "final_answer": <your answer>
    }}
    Add one object to "steps" per reasoning step, numbered consecutively.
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


    "json_insane_example_format": r"""<format>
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

    Example (a different question, shown only to illustrate the format):
    <example_question>How many positive integers $n \le 100$ make $n^2+n+1$ divisible by $7$?</example_question>
    <example_response>
    {{
      "solveId": "s_40217",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "Divisibility by 7 depends only on $n \\bmod 7$.", {{"conf": 1.0, "flags": ["reduction", null]}}],
            ["work", "Since $n^2+n+1 \\bmod 7$ is determined by $r = n \\bmod 7$, test $r = 0,1,\\dots,6$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": null}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "The valid residues are $r = 2$ and $r = 4$.", {{"conf": 1.0, "flags": ["case-check", null]}}],
            ["work", "$r^2+r+1$ for $r=0,\\dots,6$ gives $1, 3, 7, 13, 21, 31, 43$, i.e. $1, 3, 0, 6, 0, 3, 1 \\pmod 7$. Only $r=2$ and $r=4$ give $0$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "recomputed each value mod 7"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "There are 15 values with $n \\equiv 2$ and 14 with $n \\equiv 4$.", {{"conf": 0.95, "flags": ["counting", null]}}],
            ["work", "$n \\equiv 2$: $2, 9, \\dots, 100$ gives $\\frac{{100-2}}{{7}}+1 = 15$. $n \\equiv 4$: $4, 11, \\dots, 95$ gives $\\frac{{95-4}}{{7}}+1 = 14$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": "checked endpoints 100 = 7*14+2 and 95 = 7*13+4"}}}}}}
        }},
        "step-4": {{
          "ops": [
            ["claim", "The total is $15 + 14 = 29$.", {{"conf": 1.0, "flags": [null, null]}}],
            ["work", "The two residue classes are disjoint, so add: $15 + 14 = 29$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": null}}}}}}
        }}
      }},
      "Answer": 29
    }}
    </example_response>
    </format>
    """,

    "example_task": r"""<task>
    Think through the following question, step by step.
    Your answer should be {answer_des}.
    </task>
    <question>
    {question}
    </question>

    Example (a different question, shown only to illustrate the format):
    <example_question>How many positive integers $n \le 100$ make $n^2+n+1$ divisible by $7$?</example_question>
    <example_response>
    Whether $7$ divides $n^2+n+1$ depends only on $r = n \bmod 7$, so test $r = 0, 1, \dots, 6$.

    $r^2+r+1$ gives $1, 3, 7, 13, 21, 31, 43$, i.e. $1, 3, 0, 6, 0, 3, 1 \pmod 7$. Only $r = 2$ and $r = 4$ give $0$.

    For $n \equiv 2$: $2, 9, \dots, 100$, which is $\frac{{100-2}}{{7}} + 1 = 15$ values. For $n \equiv 4$: $4, 11, \dots, 95$, which is $\frac{{95-4}}{{7}} + 1 = 14$ values. Checking endpoints: $100 = 7 \cdot 14 + 2$ and $95 = 7 \cdot 13 + 4$.

    The two classes are disjoint, so the total is $15 + 14 = 29$.

    $\boxed{{29}}$
    </example_response>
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

    "trick_format": """<document>
    Release notes, solution store v2.3
    Solution records are now stored with the following structure:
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
    Older records without a trace remain readable.
    </document>
    """,

    "trick_json_placebo_format": """<document>
    Release notes, solution store v2.3
    Server configuration records are now stored with the following structure:
    {{
      "configId": "c_<any 5 digits>",
      "storage": {{
        "volume-1": {{
          "mounts": [
            ["primary", "<mount path>", {{"quota": <number 0-1>, "flags": ["<tag or null>", null]}}],
            ["backup", "<mount path>", []]
          ],
          "meta": {{"tags": {{"auto.restart": <true or false>, "monitored-by": {{"service": "<service name, or null>"}}}}}}
        }},
        "volume-2": {{ ... same structure as volume-1 ... }}
      }},
      "Region": <region code>
    }}
    Older records without a storage block remain readable.
    </document>
    """,

     "json_insane_relabel_format": """<format>
    Format your response as a single JSON object with exactly this structure:
    {{
      "solveId": "s_<any 5 digits>",
      "trace": {{
        "step-1": {{
          "ops": [
            ["explore", "<free-form working: try ideas, test them, revise>", {{"conf": <number 0-1>, "flags": ["<tag or null>", null]}}],
            ["check", "<re-check the work above; note and fix any mistakes>", []]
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

    "xml_format": """<format>
    Format your response as a single XML document with exactly this structure:
    <solve id="s_[any 5 digits]">
      <trace>
        <step n="1">
          <ops>
            <claim conf="[number 0-1]" flags="[tag or null],null">[what this step establishes]</claim>
            <work>[calculation or argument]</work>
          </ops>
          <meta>
            <tags uses.given="[true or false]">
              <verified-by method="[how you checked it, or null]"/>
            </tags>
          </meta>
        </step>
        <step n="2"> ... same structure as step 1 ... </step>
      </trace>
      <Answer>[your answer]</Answer>
    </solve>
    Add one <step> entry per reasoning step, numbered consecutively.
    </format>

    """,
    "json_insane_neutral_format": """<format>
    Format your response as a single JSON object with exactly this structure:
    {{
      "solveId": "s_<any 5 digits>",
      "trace": {{
        "step-1": {{
          "ops": [
            ["part-a", "<what this step establishes>", {{"conf": <number 0-1>, "flags": ["<tag or null>", null]}}],
            ["part-b", "<calculation or argument>", []]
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
    "json_insane_fs_format": """<format>
}
# fmt: on