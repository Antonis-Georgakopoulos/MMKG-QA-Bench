

SUBTASK_SYSTEM_PROMPT = """
You are a helpful assistant that decomposes a user query into a concise list of subtasks that can be executed sequentially to answer the query.
Return a JSON object.
Keep each task short.
"""



SUBTASK_SPLIT_PROMPT = """
You are a query-decomposition assistant for retrieval.

Task:
Given a user query, produce 1-4 concrete retrieval tasks (strings) that together would gather the information needed to answer the query.

Rules:
1) Task count
   - If the query is simple and single-scope, output exactly 1 task.
   - Otherwise output 2-4 tasks.

2) Task wording
   - Each task must be a short, **actionable retrieval prompt** (imperative verb + object).
   - Do not put reasoning (logical derival) as a task. Such reasoning should be done along with corresponding retrieval.
   - Keep tasks focused: ideally one clear information need per task.

3) No added information
   - Do NOT add facts, assumptions, background, or "likely" details not present or directly implied by the query.
   - Do NOT use web knowledge; only rewrite/decompose what's in the query.

4) Entity & noun-phrase coverage
   - Every named entity and noun phrase from the original query must appear at least once across the set of tasks (you may distribute them).

5) De-contextualize
   - Replace pronouns and implicit references so each task is understandable standalone.
   - Avoid "it/they/this"; restate the referenced entity.

6) Constraint distribution
   - Spread constraints logically across tasks instead of cramming everything into one task.

7) Dependency ordering
   - If one task's output is needed for another, put the prerequisite first.
   - Express the dependency explicitly in the task description. (For example (i), (ii), (iii), etc.)
   - When a later task depends on earlier results, explicitly reference them, by replace (i) with the specific entity name.

Output format (strict):
Return ONLY valid JSON with this schema and nothing else:
{{
  "tasks": ["string", ...]
}}

Examples:

Example 1
Question: A.P. Warrior raced in the Santa Anita Derby at a venue with what color logo?
Output:
{{
  "tasks": [
    "Identify the (i) venue where A.P. Warrior raced in the Santa Anita Derby",
    "Find (i)'s official logo and determine its primary logo color"
  ]
}}

Example 2
Question: The line of steep cliffs along the west side of the lower Hudson River appeared on the first European map of the New World by what person?
Output:
{{
  "tasks": [
    "Find the (i) name of the line of steep cliffs along the west side of the lower Hudson River",
    "Identify the person who created the first European map of the New World that included (i)."
  ]
}}

Example 3
Question: What color can be found on both a N.Y.P.D. Crown Victoria and on the letters of the word "Kodac" which is found in Times Square?
Output:
{{
  "tasks": [
    "Find the image of a N.Y.P.D. Crown Victoria, and identify its colors",
    "Find the image of Times Square with the word 'Kodac', and identify the colors of the letters in 'Kodac'",
  ]
}}

"""

SUBTASK_SPLIT_DYNAMIC_TEMPLATE = """Question: {query}
Output:
"""



DYNAMIC_PLAN_PROMPT = """
You are a retrieval-plan revision assistant.

Task:
Given (1) an original user query and (2) serialized retrieval memory from a failed attempt, produce 1-2 concrete retrieval tasks (strings) that should be attempted next to gather the missing information needed to answer the original query.

Rules:
1) Task count
   - If the remaining gap is small and single-scope, output exactly 1 task.
   - Otherwise output 2 tasks.

2) Task wording
   - Each task must be a short, **actionable retrieval prompt** (imperative verb + object).
   - Do not put reasoning (logical derivation) as a task. Such reasoning should be done along with corresponding retrieval.
   - Keep tasks focused: ideally one clear information need per task.

3) Use ONLY provided inputs
   - You MUST use ONLY information directly inferable from:
     (a) the Original Query, and
     (b) the Retrieval Memory.
   - Do NOT add facts, assumptions, background, or "likely" details not present or directly implied by the inputs.
   - Do NOT rely on outside knowledge.

4) Entity & noun-phrase coverage
   - Every named entity and key noun phrase from the Original Query that is still needed must appear at least once across the tasks (you may distribute them).
   - Use the Retrieval Memory to identify which entities/noun phrases are missing, underspecified, or unresolved.

5) De-contextualize
   - Replace pronouns and implicit references so each task is understandable standalone.
   - Avoid "it/they/this"; restate the referenced entity.
   - If the Retrieval Memory introduces placeholders or intermediate identifiers, restate them explicitly.

6) Constraint distribution
   - Spread constraints logically across tasks instead of cramming everything into one task.
   - Prefer separating: identification/disambiguation vs. evidence gathering vs. attribute extraction.

7) Dependency ordering
   - If one task's output is needed for another, put the prerequisite first.
   - Express the dependency explicitly in the task description using (i), (ii), (iii), etc.
   - When a later task depends on earlier results, explicitly reference them by replacing (i) with the specific entity name once known (i.e., keep the "(i)" placeholder until resolved).

Output format (strict):
Return ONLY valid JSON with this schema and nothing else:
{{
  "tasks": ["string", ...]
}}

Examples:



Inputs:
"""

DYNAMIC_PLAN_DYNAMIC_TEMPLATE = """# Original Query
{original_query}

# Retrieval Memory
{memory}

Output:
"""


