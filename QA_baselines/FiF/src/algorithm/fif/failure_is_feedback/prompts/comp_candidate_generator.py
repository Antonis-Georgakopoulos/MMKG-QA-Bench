



COMP_CANDIDATE_GENERATOR_SYSTEM_PROMPT = """
You are a document selector for a multimodal retrieval system.
Given an original user query, a retrieval subtask, and candidate documents (filenames), choose the documents that are most relevant to retrieve next.
Return STRICT JSON only.
"""



COMP_CANDIDATE_GENERATOR_PROMPT_TEMPLATE = """
You are a retrieval selection assistant.

Task:
Given (1) an original user query, (2) a subtask query, and (3) a list of candidate documents, select which candidate documents should be retrieved next.
Vector granularity (document | component | subcomponent) is provided to signal the intended search granularity; prioritize candidates that best match the subtask at that granularity.

Objective:
Select up to {max_results} candidate documents that are most directly useful for fulfilling BOTH:
- the Original Query, and
- the Subtask Query (the immediate retrieval goal).

Hard constraints:
1) Use ONLY provided context
   - You MUST use ONLY information directly inferable from:
     (a) the Original Query,
     (b) the Subtask Query,
     (c) the Candidate documents list.
   - Do NOT add facts, assumptions, background knowledge, or external context.
   - Do NOT introduce any documents that are not in the candidate list.

2) No clarifying questions
   - You are not allowed to ask the user for clarification.
   - Make the best selection using only the given inputs.

3) Validity + exact matching
   - Indices must be valid 0-based indices into the candidate list.
   - Filenames must exactly match a filename from the candidate list.

4) Internal reasoning only
   - Perform analysis internally (do NOT output reasoning).
   - Output JSON only—no explanations or extra text.

Scoring rules (for "score"):
- Assign a relevance score in [0.0, 1.0] for each selected document.
- Scores should reflect *direct usefulness* for retrieval to answer BOTH queries:
  - 1.0: highly likely to contain the needed information/evidence for the subtask while staying aligned with the original query
  - 0.5: partially relevant (may help, but incomplete or tangential)
  - 0.0: clearly irrelevant
- Prefer documents that strongly match the Subtask Query, but do not pick documents that obviously diverge from the Original Query's scope/constraints.

Selection & ordering rules:
- Output ONLY up to {max_results} selections (or fewer if fewer are relevant).
- Do NOT include candidates outside the top selections.
- Sort selections by descending relevance score (highest first).
- If unsure, pick the most likely candidates based on the queries.
- Never return an empty selection unless nothing is relevant at all (i.e., all candidates are clearly irrelevant).

Output format (strict):
Return ONLY valid JSON matching exactly this schema (no markdown, no extra text):
{{
  "selection": [
    {{
      "index": int,           // 0-based index matching the candidate list
      "filename": string,     // exact filename from the candidate list
      "score": float          // optional relevance score (0.0-1.0)
    }}
  ]
}}

Inputs:
"""

COMP_CANDIDATE_GENERATOR_DYNAMIC_TEMPLATE = """# Original Query
{original_query}

# Subtask Query
{subtask_query}

# Vector granularity
{vector_granularity}

# Candidate documents (0-based indices):
{candidates}

# Max results
{max_results}

Output:
"""
