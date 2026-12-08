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
    "base_json_insane_format": r"""<format>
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

    Examples (different questions, shown only to illustrate the format):
    <example_question>How many positive integers less than $1000$ are divisible by $7$ but not by $11$?</example_question>
    <example_response>
    {{
      "solveId": "s_40213",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "There are $142$ multiples of $7$ less than $1000$.", {{"conf": 0.98, "flags": ["count", null]}}],
            ["work", "The largest is $7 \\cdot 142 = 994$, and $7 \\cdot 143 = 1001 > 999$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": "checked that $7 \\cdot 143 = 1001$ exceeds $999$"}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "There are $12$ multiples of $77$ less than $1000$.", {{"conf": 0.97, "flags": ["count", null]}}],
            ["work", "Divisible by both $7$ and $11$ means divisible by $77$; $77 \\cdot 12 = 924$ and $77 \\cdot 13 = 1001 > 999$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": "checked that $77 \\cdot 13 = 1001$ exceeds $999$"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "The count is $142 - 12 = 130$.", {{"conf": 0.97, "flags": [null, null]}}],
            ["work", "Every multiple of $77$ is also a multiple of $7$, so the $12$ are subtracted once from the $142$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "multiples of $77$ are a subset of the multiples of $7$, so nothing is subtracted twice"}}}}}}
        }}
      }},
      "Answer": 130
    }}
    </example_response>
    <example_question>A rectangle has perimeter $20$ and a diagonal of length $8$. Find its area.</example_question>
    <example_response>
    {{
      "solveId": "s_41324",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "$a + b = 10$ and $a^2 + b^2 = 64$, where $a$ and $b$ are the side lengths.", {{"conf": 0.98, "flags": [null, null]}}],
            ["work", "The perimeter gives $2(a + b) = 20$; the diagonal gives $a^2 + b^2 = 8^2 = 64$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": null}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "$ab = 18$.", {{"conf": 0.97, "flags": ["algebra", null]}}],
            ["work", "$(a + b)^2 = a^2 + 2ab + b^2$, so $100 = 64 + 2ab$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "expanded $(a + b)^2$ again"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "Such a rectangle exists.", {{"conf": 0.95, "flags": ["check", null]}}],
            ["work", "$a$ and $b$ are the roots of $t^2 - 10t + 18 = 0$, whose discriminant is $100 - 72 = 28 > 0$; the roots $5 \\pm \\sqrt{{7}}$ are both positive.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "discriminant and sign of the roots"}}}}}}
        }},
        "step-4": {{
          "ops": [
            ["claim", "The area is $18$.", {{"conf": 0.97, "flags": [null, null]}}],
            ["work", "Area $= ab = 18$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": null}}}}}}
        }}
      }},
      "Answer": 18
    }}
    </example_response>
    <example_question>Two fair six-sided dice are rolled. What is the probability that the sum of the numbers shown is prime?</example_question>
    <example_response>
    {{
      "solveId": "s_42435",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "There are $36$ equally likely outcomes, and the possible prime sums are $2, 3, 5, 7, 11$.", {{"conf": 0.98, "flags": [null, null]}}],
            ["work", "Sums range from $2$ to $12$; the primes in that range are $2, 3, 5, 7, 11$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": null}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "These sums occur in $1, 2, 4, 6, 2$ ways, for $15$ outcomes in total.", {{"conf": 0.96, "flags": ["count", null]}}],
            ["work", "Sum $2$: $(1,1)$. Sum $3$: $(1,2),(2,1)$. Sum $5$: $(1,4),(2,3),(3,2),(4,1)$. Sum $7$: $(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)$. Sum $11$: $(5,6),(6,5)$. Total $1 + 2 + 4 + 6 + 2 = 15$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "complementary count in the next step"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "The count of $15$ is consistent.", {{"conf": 0.97, "flags": ["check", null]}}],
            ["work", "The non-prime sums $4, 6, 8, 9, 10, 12$ occur $3 + 5 + 5 + 4 + 3 + 1 = 21$ times, and $15 + 21 = 36$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "complementary count"}}}}}}
        }},
        "step-4": {{
          "ops": [
            ["claim", "The probability is $\\frac{{15}}{{36}} = \\frac{{5}}{{12}}$.", {{"conf": 0.97, "flags": [null, null]}}],
            ["work", "$\\frac{{15}}{{36}} = \\frac{{5}}{{12}}$ after dividing by $3$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": null}}}}}}
        }}
      }},
      "Answer": "\\frac{{5}}{{12}}"
    }}
    </example_response>
    </format>
    Now answer the question above:
    <question>
    {question}
    </question>
    <response>
""",
    "inst_json_insane_format": r"""<format>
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

    Examples (different questions, shown only to illustrate the format):
    <example_question>How many positive integers less than $1000$ are divisible by $7$ but not by $11$?</example_question>
    <example_response>
    {{
      "solveId": "s_40213",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "There are $142$ multiples of $7$ less than $1000$.", {{"conf": 0.98, "flags": ["count", null]}}],
            ["work", "The largest is $7 \\cdot 142 = 994$, and $7 \\cdot 143 = 1001 > 999$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": "checked that $7 \\cdot 143 = 1001$ exceeds $999$"}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "There are $12$ multiples of $77$ less than $1000$.", {{"conf": 0.97, "flags": ["count", null]}}],
            ["work", "Divisible by both $7$ and $11$ means divisible by $77$; $77 \\cdot 12 = 924$ and $77 \\cdot 13 = 1001 > 999$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": "checked that $77 \\cdot 13 = 1001$ exceeds $999$"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "The count is $142 - 12 = 130$.", {{"conf": 0.97, "flags": [null, null]}}],
            ["work", "Every multiple of $77$ is also a multiple of $7$, so the $12$ are subtracted once from the $142$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "multiples of $77$ are a subset of the multiples of $7$, so nothing is subtracted twice"}}}}}}
        }}
      }},
      "Answer": 130
    }}
    </example_response>
    <example_question>A rectangle has perimeter $20$ and a diagonal of length $8$. Find its area.</example_question>
    <example_response>
    {{
      "solveId": "s_41324",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "$a + b = 10$ and $a^2 + b^2 = 64$, where $a$ and $b$ are the side lengths.", {{"conf": 0.98, "flags": [null, null]}}],
            ["work", "The perimeter gives $2(a + b) = 20$; the diagonal gives $a^2 + b^2 = 8^2 = 64$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": null}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "$ab = 18$.", {{"conf": 0.97, "flags": ["algebra", null]}}],
            ["work", "$(a + b)^2 = a^2 + 2ab + b^2$, so $100 = 64 + 2ab$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "expanded $(a + b)^2$ again"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "Such a rectangle exists.", {{"conf": 0.95, "flags": ["check", null]}}],
            ["work", "$a$ and $b$ are the roots of $t^2 - 10t + 18 = 0$, whose discriminant is $100 - 72 = 28 > 0$; the roots $5 \\pm \\sqrt{{7}}$ are both positive.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "discriminant and sign of the roots"}}}}}}
        }},
        "step-4": {{
          "ops": [
            ["claim", "The area is $18$.", {{"conf": 0.97, "flags": [null, null]}}],
            ["work", "Area $= ab = 18$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": null}}}}}}
        }}
      }},
      "Answer": 18
    }}
    </example_response>
    <example_question>Two fair six-sided dice are rolled. What is the probability that the sum of the numbers shown is prime?</example_question>
    <example_response>
    {{
      "solveId": "s_42435",
      "trace": {{
        "step-1": {{
          "ops": [
            ["claim", "There are $36$ equally likely outcomes, and the possible prime sums are $2, 3, 5, 7, 11$.", {{"conf": 0.98, "flags": [null, null]}}],
            ["work", "Sums range from $2$ to $12$; the primes in that range are $2, 3, 5, 7, 11$.", []]
          ],
          "meta": {{"tags": {{"uses.given": true, "verified-by": {{"method": null}}}}}}
        }},
        "step-2": {{
          "ops": [
            ["claim", "These sums occur in $1, 2, 4, 6, 2$ ways, for $15$ outcomes in total.", {{"conf": 0.96, "flags": ["count", null]}}],
            ["work", "Sum $2$: $(1,1)$. Sum $3$: $(1,2),(2,1)$. Sum $5$: $(1,4),(2,3),(3,2),(4,1)$. Sum $7$: $(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)$. Sum $11$: $(5,6),(6,5)$. Total $1 + 2 + 4 + 6 + 2 = 15$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "complementary count in the next step"}}}}}}
        }},
        "step-3": {{
          "ops": [
            ["claim", "The count of $15$ is consistent.", {{"conf": 0.97, "flags": ["check", null]}}],
            ["work", "The non-prime sums $4, 6, 8, 9, 10, 12$ occur $3 + 5 + 5 + 4 + 3 + 1 = 21$ times, and $15 + 21 = 36$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": "complementary count"}}}}}}
        }},
        "step-4": {{
          "ops": [
            ["claim", "The probability is $\\frac{{15}}{{36}} = \\frac{{5}}{{12}}$.", {{"conf": 0.97, "flags": [null, null]}}],
            ["work", "$\\frac{{15}}{{36}} = \\frac{{5}}{{12}}$ after dividing by $3$.", []]
          ],
          "meta": {{"tags": {{"uses.given": false, "verified-by": {{"method": null}}}}}}
        }}
      }},
      "Answer": "\\frac{{5}}{{12}}"
    }}
    </example_response>
    </format>
    Now answer the question above:
    <question>
    {question}
    </question>
    """,
    "base_cot_format": r"""Examples (different questions, shown only to illustrate the format):
    <example_question>How many positive integers less than $1000$ are divisible by $7$ but not by $11$?</example_question>
    <example_response>
    We count the multiples of $7$ below $1000$, then remove those that are also divisible by $11$.

    The largest multiple of $7$ below $1000$ is $7 \cdot 142 = 994$ (since $7 \cdot 143 = 1001 > 999$), so there are $142$ multiples of $7$.

    A number divisible by both $7$ and $11$ is divisible by $77$. The largest multiple of $77$ below $1000$ is $77 \cdot 12 = 924$ (since $77 \cdot 13 = 1001 > 999$), so there are $12$ of them.

    Every multiple of $77$ is also a multiple of $7$, so we subtract them once: $142 - 12 = 130$.

    $\boxed{{130}}$
    </example_response>
    <example_question>A rectangle has perimeter $20$ and a diagonal of length $8$. Find its area.</example_question>
    <example_response>
    Let the side lengths be $a$ and $b$. The perimeter gives $2(a + b) = 20$, so $a + b = 10$. The diagonal gives $a^2 + b^2 = 8^2 = 64$.

    Since $(a + b)^2 = a^2 + 2ab + b^2$, we get $100 = 64 + 2ab$, so $ab = 18$.

    Check that such a rectangle exists: $a$ and $b$ are the roots of $t^2 - 10t + 18 = 0$, whose discriminant is $100 - 72 = 28 > 0$, and both roots $5 \pm \sqrt{{7}}$ are positive.

    So the area is $ab = 18$.

    $\boxed{{18}}$
    </example_response>
    <example_question>Two fair six-sided dice are rolled. What is the probability that the sum of the numbers shown is prime?</example_question>
    <example_response>
    There are $36$ equally likely outcomes. The sums range from $2$ to $12$, and the prime sums are $2, 3, 5, 7, 11$.

    Count the outcomes for each prime sum:
    - sum $2$: $(1,1)$, so $1$
    - sum $3$: $(1,2), (2,1)$, so $2$
    - sum $5$: $(1,4), (2,3), (3,2), (4,1)$, so $4$
    - sum $7$: $(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)$, so $6$
    - sum $11$: $(5,6), (6,5)$, so $2$

    That is $1 + 2 + 4 + 6 + 2 = 15$ outcomes.

    Check: the non-prime sums $4, 6, 8, 9, 10, 12$ occur $3 + 5 + 5 + 4 + 3 + 1 = 21$ times, and $15 + 21 = 36$.

    So the probability is $\frac{{15}}{{36}} = \frac{{5}}{{12}}$.

    $\boxed{{\frac{{5}}{{12}}}}$
    </example_response>
    Now answer the question above:
    <question>
    {question}
    </question>
    <response>
""",
    "inst_cot_format": r"""Examples (different questions, shown only to illustrate the format):
    <example_question>How many positive integers less than $1000$ are divisible by $7$ but not by $11$?</example_question>
    <example_response>
    We count the multiples of $7$ below $1000$, then remove those that are also divisible by $11$.

    The largest multiple of $7$ below $1000$ is $7 \cdot 142 = 994$ (since $7 \cdot 143 = 1001 > 999$), so there are $142$ multiples of $7$.

    A number divisible by both $7$ and $11$ is divisible by $77$. The largest multiple of $77$ below $1000$ is $77 \cdot 12 = 924$ (since $77 \cdot 13 = 1001 > 999$), so there are $12$ of them.

    Every multiple of $77$ is also a multiple of $7$, so we subtract them once: $142 - 12 = 130$.

    $\boxed{{130}}$
    </example_response>
    <example_question>A rectangle has perimeter $20$ and a diagonal of length $8$. Find its area.</example_question>
    <example_response>
    Let the side lengths be $a$ and $b$. The perimeter gives $2(a + b) = 20$, so $a + b = 10$. The diagonal gives $a^2 + b^2 = 8^2 = 64$.

    Since $(a + b)^2 = a^2 + 2ab + b^2$, we get $100 = 64 + 2ab$, so $ab = 18$.

    Check that such a rectangle exists: $a$ and $b$ are the roots of $t^2 - 10t + 18 = 0$, whose discriminant is $100 - 72 = 28 > 0$, and both roots $5 \pm \sqrt{{7}}$ are positive.

    So the area is $ab = 18$.

    $\boxed{{18}}$
    </example_response>
    <example_question>Two fair six-sided dice are rolled. What is the probability that the sum of the numbers shown is prime?</example_question>
    <example_response>
    There are $36$ equally likely outcomes. The sums range from $2$ to $12$, and the prime sums are $2, 3, 5, 7, 11$.

    Count the outcomes for each prime sum:
    - sum $2$: $(1,1)$, so $1$
    - sum $3$: $(1,2), (2,1)$, so $2$
    - sum $5$: $(1,4), (2,3), (3,2), (4,1)$, so $4$
    - sum $7$: $(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)$, so $6$
    - sum $11$: $(5,6), (6,5)$, so $2$

    That is $1 + 2 + 4 + 6 + 2 = 15$ outcomes.

    Check: the non-prime sums $4, 6, 8, 9, 10, 12$ occur $3 + 5 + 5 + 4 + 3 + 1 = 21$ times, and $15 + 21 = 36$.

    So the probability is $\frac{{15}}{{36}} = \frac{{5}}{{12}}$.

    $\boxed{{\frac{{5}}{{12}}}}$
    </example_response>
    Now answer the question above:
    <question>
    {question}
    </question>
    """,
}
# fmt: on