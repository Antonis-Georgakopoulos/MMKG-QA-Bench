# Evaluation results

Scores are percentages of all 200 gold questions per dataset and question type; unanswered or failed questions count as wrong. — = no run.

## Table 1. Overall accuracy (%) and efficiency

<table>
<thead>
<tr><th rowspan="2">Approach</th><th rowspan="2">Model</th><th colspan="2">DB15K</th><th colspan="2">FB15K-237</th><th colspan="2">Efficiency</th></tr>
<tr><th>Point (EM)</th><th>Filtering (Set EM)</th><th>Point (EM)</th><th>Filtering (Set EM)</th><th>Median time (s)</th><th>Failure rate (%)</th></tr>
</thead>
<tbody>
<tr><td>FiF-RAG</td><td>GPT-6 Luna</td><td align="right">68.0</td><td align="right">41.0</td><td align="right">58.5</td><td align="right">38.5</td><td align="right">85.3</td><td align="right">0.0</td></tr>
<tr><td>FiF-RAG</td><td>Mistral Small 3.2</td><td align="right">36.0</td><td align="right">7.0</td><td align="right">34.0</td><td align="right">5.0</td><td align="right">168.7</td><td align="right">0.0</td></tr>
<tr><td>Query-Driven RAG</td><td>GPT-6 Luna</td><td align="right">50.0</td><td align="right">33.5</td><td align="right">35.5</td><td align="right">25.5</td><td align="right">15.6</td><td align="right">42.3</td></tr>
<tr><td>Query-Driven RAG</td><td>Mistral Small 3.2</td><td align="right">20.0</td><td align="right">1.0</td><td align="right">5.0</td><td align="right">0.5</td><td align="right">53.9</td><td align="right">83.8</td></tr>
<tr><td>Text-to-SQL (DuckDB)</td><td>GPT-6 Luna</td><td align="right">65.5</td><td align="right">83.5</td><td align="right">59.5</td><td align="right">53.0</td><td align="right">74.6</td><td align="right">3.1</td></tr>
<tr><td>Text-to-SQL (DuckDB)</td><td>Mistral Small 3.2</td><td align="right">3.0</td><td align="right">3.0</td><td align="right">1.5</td><td align="right">2.5</td><td align="right">127.1</td><td align="right">48.5</td></tr>
<tr><td>Agentic</td><td>GPT-6 Luna</td><td align="right">13.5</td><td align="right">6.5</td><td align="right">11.0</td><td align="right">4.5</td><td align="right">22.8</td><td align="right">0.0</td></tr>
<tr><td>Agentic</td><td>Mistral Small 3.2</td><td align="right">0.0</td><td align="right">0.0</td><td align="right">1.0</td><td align="right">0.0</td><td align="right">315.8</td><td align="right">39.8</td></tr>
</tbody>
</table>

Efficiency covers all attempted questions, including failed ones, pooled over both datasets and both question types (800 per row). Median time = end-to-end seconds per question. Failure rate = questions not answered (defined below Table 3).

† DB15K only (400 questions): the agentic system was not run with Mistral on FB15K-237, so these values are not directly comparable with the other rows.

## Table 2. Point (EM): accuracy (correct / total) and questions answered

| Approach | Model | DB15K accuracy | DB15K answered | FB15K-237 accuracy | FB15K-237 answered |
|---|---|---:|---:|---:|---:|
| FiF-RAG | GPT-6 Luna | 68.0 (136/200) | 200/200 | 58.5 (117/200) | 200/200 |
| FiF-RAG | Mistral Small 3.2 | 36.0 (72/200) | 200/200 | 34.0 (68/200) | 200/200 |
| Query-Driven RAG | GPT-6 Luna | 50.0 (100/200) | 130/200 | 35.5 (71/200) | 120/200 |
| Query-Driven RAG | Mistral Small 3.2 | 20.0 (40/200) | 71/200 | 5.0 (10/200) | 44/200 |
| Text-to-SQL (DuckDB) | GPT-6 Luna | 65.5 (131/200) | 198/200 | 59.5 (119/200) | 189/200 |
| Text-to-SQL (DuckDB) | Mistral Small 3.2 | 3.0 (6/200) | 94/200 | 1.5 (3/200) | 82/200 |
| Agentic | GPT-6 Luna | 13.5 (27/200) | 200/200 | 11.0 (22/200) | 200/200 |
| Agentic | Mistral Small 3.2 | 0.0 (0/200) | 60/200 | 1.0 (2/200) | 170/200 |

## Table 3. Filtering (Set EM): accuracy (correct / total) and questions answered

| Approach | Model | DB15K accuracy | DB15K answered | FB15K-237 accuracy | FB15K-237 answered |
|---|---|---:|---:|---:|---:|
| FiF-RAG | GPT-6 Luna | 41.0 (82/200) | 200/200 | 38.5 (77/200) | 200/200 |
| FiF-RAG | Mistral Small 3.2 | 7.0 (14/200) | 200/200 | 5.0 (10/200) | 200/200 |
| Query-Driven RAG | GPT-6 Luna | 33.5 (67/200) | 109/200 | 25.5 (51/200) | 103/200 |
| Query-Driven RAG | Mistral Small 3.2 | 1.0 (2/200) | 8/200 | 0.5 (1/200) | 7/200 |
| Text-to-SQL (DuckDB) | GPT-6 Luna | 83.5 (167/200) | 196/200 | 53.0 (106/200) | 192/200 |
| Text-to-SQL (DuckDB) | Mistral Small 3.2 | 3.0 (6/200) | 96/200 | 2.5 (5/200) | 140/200 |
| Agentic | GPT-6 Luna | 6.5 (13/200) | 200/200 | 4.5 (9/200) | 200/200 |
| Agentic | Mistral Small 3.2 | 0.0 (0/200) | 67/200 | 0.0 (0/200) | 185/200 |

"Answered" = the system returned a response, even an empty or incorrect one (e.g. "unknown", an empty SQL result, a refusal). Not answered = execution failure, timeout, context overflow or missing response. Both count in the 200-question denominator.
