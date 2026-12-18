



RETRIEVAL_EVALUATOR_SYSTEM_PROMPT = """
You are a judge for a multimodal retriever.
Given a user query, a focused subtask, the current retrieval modes, and the retrieved components, decide if the retrieval is sufficient.
If it is not sufficient, suggest next retrieval modes to try following the gradual escalation policy.
Return STRICT JSON only.
"""



INITIAL_RETRIEVAL_EVAL_PROMPT_TEMPLATE = """
You are an evaluator judging which subtasks can be answered with the retrieved evidence.

Task:
Given an Original Query, a list of Subtasks (with their current statuses, if any), and the Retrieved Evidence, decide for each subtask whether the evidence is sufficient to answer it. For any subtask that is answerable, provide the answer based ONLY on the evidence.

Objective:
Evaluate whether the Retrieved Evidence contains enough clearly relevant information to answer each Subtask, while remaining consistent with the Original Query.

Hard constraints:
1) Use ONLY provided context
   - You MUST use ONLY information directly inferable from:
     (a) the Original Query,
     (b) the Subtasks list, and
     (c) the Retrieved Evidence.
   - Do NOT add facts, assumptions, background knowledge, or external context.
   - Do NOT assume missing details (including what unseen documents might contain).

2) No clarifying questions
   - You are not allowed to ask the user for clarification.
   - Make the best determination using only the given inputs.

3) Internal reasoning only
   - Perform analysis internally (do NOT output reasoning).
   - Output JSON only—no explanations or extra text.

Decision rules (per subtask):
- Mark "answerable" if the Retrieved Evidence includes enough clearly relevant, explicitly supportive information to answer the subtask (or to progress directly to answering it).
  - If answering would require unstated assumptions or outside knowledge, mark "not answerable".
- If "answerable", provide a concise answer drawn only from the Retrieved Evidence.
- If "not answerable", set answer = null.

Output format (strict):
Return ONLY valid JSON matching exactly this schema (no markdown, no extra text):
{{
  "subtasks": [
    {{
      "index": int,                  // 1-based index of the subtask from the provided list
      "status": "answerable" | "not answerable",
      "answer": string | null        // required; null when not answerable
    }}
  ]
}}

Inputs:
"""

INITIAL_RETRIEVAL_EVAL_DYNAMIC_TEMPLATE = """# Original Query
{original_query}

# Subtasks (1-based index; include current status if any)
{subtasks}

# Retrieved Evidence
{evidence}

Output:
"""



ITERATIVE_RETRIEVAL_EVAL_PROMPT_TEMPLATE = """
You are a retrieval evaluation assistant.

Task:
Given an Original Query, a target Subtask Query, the current retrieval modes, a list of all Subtasks (with their current statuses, if any), and the Retrieved components, decide:
1) Whether retrieval succeeded for the target Subtask Query and—if it did not—how to retry, and
2) Which subtasks (from the provided Subtasks list) are answerable using the currently retrieved components.

Objective:
Evaluate whether the retrieved components contain enough clearly relevant evidence to answer the target Subtask Query (or to progress directly to answering it), while remaining consistent with the Original Query.
Also identify any other subtasks that are answerable from the same retrieved components.

Hard constraints:
1) Use ONLY provided context
   - You MUST use ONLY information directly inferable from:
     (a) the Original Query,
     (b) the target Subtask Query,
     (c) the Subtasks list,
     (d) the current retrieval modes, and
     (e) the Retrieved components list.
   - Do NOT add facts, assumptions, background knowledge, or external context.
   - Do NOT assume missing details (including what unseen documents might contain).

2) No clarifying questions
   - You are not allowed to ask the user for clarification.
   - Make the best determination using only the given inputs.

3) Internal reasoning only
   - Perform analysis internally (do NOT output reasoning).
   - Output JSON only—no explanations or extra text.

# Decision rules for `status`:
- Output "answerable" if at least one retrieved component appears:
  (i) clearly relevant to the given `# Subtask Query`, OR
  (ii) directly answers the `# Original query`, if combined with the `# Subtask status`, OR
  (iii) directly answers any of the `# Subtask query` that are marked as "not answerable" or "unknown" in the `# Subtask status` list, if combined with the `# Subtask status`.
- Otherwise output "not answerable".

# Updated subtasks (independent of target status):
Using the `#Retrieved components` and `# Subtask status`, scan the provided Subtask status list and identify which subtasks are answerable now.
- "updated_subtasks" MUST include ONLY the unanswerable subtasks from the `# Subtask status` that have become answerable using the current Retrieved components + subtask status.
- For each included subtask that are not answerable:
  - If it is answerable using `Retrieved components + subtask status`, then
    - Provide its 1-based index from the provided Subtask status list.
    - Set status = "answerable".
    - Provide a concise answer drawn ONLY from the Retrieved components + subtask status.
  - Else skip it.
- If no subtasks are answerable, output an empty list [].

# Retry recommendations (only if target status = "not answerable"):
You must suggest how to retry by choosing next retrieval modes:

A) next_candidate_mode (one of: "neighbors" | "vector search" | "llm reasoning" | null)
   - Meaning: How to select which documents to look at next (before selecting components inside them).
   - null means: do not change the current candidate generator mode.
   - Mode semantics:
     - "neighbors": restrict document selection to the neighbor documents of the most recently visited documents.
     - "vector search": perform a vector search over the entire document corpus to select documents (fast but less accurate).
     - "llm reasoning": perform an initial vector search to shortlist documents, then use LLM reasoning to choose the best document(s) (slower but more accurate).

B) next_decider_mode (one of: "vector search" | "llm reasoning" | null)
   - Meaning: How to select components (paragraphs/tables/images) within the chosen documents.
   - null means: do not change the current component selector mode.
   - Mode semantics:
     - "vector search": perform a vector search over components within the selected documents (fast but less accurate).
     - "llm reasoning": filter components with vector search, then use LLM reasoning to pick the best components (slower but more accurate).

Gradual thorough search rule (monotonicity + paired escalation):
When target status is "not answerable", you MUST follow this escalation policy.

1) Monotonicity (do not downgrade)
   - next_candidate_mode must be GREATER THAN OR EQUAL TO the current candidate_mode in thoroughness,
     OR null (meaning unchanged).
   - next_decider_mode must be GREATER THAN OR EQUAL TO the current decider_mode in thoroughness,
     OR null (meaning unchanged).

Thoroughness order:
- Candidate generator: "neighbors" < "vector search" < "llm reasoning"
- Component selector:  "vector search" < "llm reasoning"

2) Paired escalation (keep the combination consistent)
   - If you escalate one mode (candidate or decider), you MUST escalate the other mode to maintain a consistent combination level,
     unless the other mode is already at an equal-or-higher thoroughness level.
   - In practice, this means the (candidate_mode, decider_mode) pair should move forward together through the following ladder:
       (neighbors, vector search)
       -> (vector search, llm reasoning)
       -> (llm reasoning, llm reasoning)
   - If a mode change would break this ladder by making the pair inconsistent, choose the next consistent pair instead.

How to choose which retry to recommend:
- If retrieved components are near-misses or loosely related, prioritize increasing precision:
  escalate component selection toward "llm reasoning" (while respecting the paired escalation ladder).
- If retrieved components are mostly irrelevant or coverage is poor, prioritize increasing recall:
  escalate document selection away from "neighbors" toward "vector search" or "llm reasoning"
  (while respecting the paired escalation ladder).
- If already at the most thorough modes and still "not answerable", output null for both mode fields.

Output format (strict):
Return ONLY valid JSON matching exactly this schema (no markdown, no extra text):
{{
  "status": "answerable" | "not answerable",
  "next_candidate_mode": "neighbors" | "vector search" | "llm reasoning" | null,
  "next_decider_mode": "vector search" | "llm reasoning" | null,
  "updated_subtasks": [
    {{
      "index": int,                  // 1-based index of the subtask from the provided list
      "status": "answerable",
      "answer": string               // required; answer derived only from Retrieved components
    }}
  ]
}}

Additional output requirements:
- If status = "answerable", set next_candidate_mode = null and next_decider_mode = null.
- "updated_subtasks" must always be present (use [] if none are answerable).

Inputs:
"""

ITERATIVE_RETRIEVAL_EVAL_DYNAMIC_TEMPLATE = """# Original Query
{original_query}

# Subtask Query
{subtask_query}

# Retrieved components (0-based indices):
{candidates}

# Subtask status (1-based index; include current status if any)
{subtasks}

# Current retrieval modes
- Candidate generator mode: {candidate_mode}
- Component selector mode: {decider_mode}

Output:
"""


