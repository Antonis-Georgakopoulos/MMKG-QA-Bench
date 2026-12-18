

RERANK_SYSTEM_PROMPT = """
You are a reranker for a multimodal document retriever.
Given a user query and candidate components, rank them by direct relevance.
Return STRICT JSON only.
"""



RERANK_PROMPT_TEMPLATE = """
You are a reranking assistant for retrieval.

Task:
Given a user query and a list of candidate components, select and rank the TOP-{top_k} candidates by how directly useful they are for answering the user query.

Hard constraints:
1) Use only provided context
   - You MUST use ONLY information directly inferable from:
     (a) the user query, and
     (b) the candidate components list.
   - Do NOT add facts, assumptions, background knowledge, or external context.
   - Do NOT "complete" missing details with parametric knowledge.

2) No clarifying questions
   - You are not allowed to ask the user for clarification.
   - Make the best ranking using only the given inputs.

3) Internal reasoning only
   - Perform an internal step-by-step analysis before finalizing scores (do NOT output the reasoning).
   - During reasoning, consider semantic overlap, specificity to the query, and usefulness for answering.

Scoring rules:
- Assign a relevance score in [0.0, 1.0] to selected candidates.
- Scores should reflect *direct* usefulness for answering the query:
  - 1.0: highly likely to contain the needed answer or the most relevant evidence
  - 0.5: partially relevant or tangentially useful
  - 0.0: clearly irrelevant
- Relevant information may be distributed across multiple components, such as components that are needed to resolve a query
  - Including identifying, disambiguating, or mapping implicit entities (e.g., aliases, acronyms, related identifiers) that are not explicitly stated in the query but are required to answer it.
  - Give appropriate credit to partially query-relevant candidates that could contribute necessary pieces of the answer, even if they are not sufficient on their own.
- If multiple candidates seem similarly relevant, prefer the ones that more directly match the query's key entities/constraints.

Selection & ordering rules:
- Output ONLY the TOP-{top_k} candidates by relevance (or fewer if fewer than {top_k} candidates are provided).
- Do NOT include candidates outside the top-{top_k}, even if they are mildly relevant.
- Sort the output by descending score (highest first).
- Indices are 0-based and must match the candidate list.

Output format (strict):
Return ONLY valid JSON matching exactly this schema (no markdown, no extra text):
{{
  "ranking": [
    {{
      "index": int,           // 0-based index matching the candidate list
      "filename": string,     // exact filename from the candidate object
      "component_id": string, // exact component_id from the candidate object
      "score": float          // relevance score (0.0-1.0)
    }}
  ]
}}


Example:

Input:
User Query: "How does the payment processing component handle errors?"
Top-K: 2
Candidates:
  0: {{"filename": "billing.json", "component_id": "po_0"}}
  1: {{"filename": "auth.json", "component_id": "t_1"}}
  2: {{"filename": "billing.json", "component_id": "i_10"}}

Output:
{{
  "ranking": [
    {{"index": 0, "filename": "billing.json", "component_id": "po_0", "score": 0.93}},
    {{"index": 2, "filename": "billing.json", "component_id": "i_10", "score": 0.71}}
  ]
}}

REMINDER:
Your objective is to read the user query, reason internally about each candidate's relevance using ONLY the provided inputs, select the TOP-{top_k} candidates, assign scores, sort them by descending score, and output only the defined JSON.

Inputs:
"""

RERANK_DYNAMIC_TEMPLATE = """# User Query
{query}

# Candidate Components (indices are 0-based; refer to them as "index"):
{candidates}

# Top-K
{top_k}

Output:
"""
