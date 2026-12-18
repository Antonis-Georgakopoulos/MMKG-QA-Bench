# Visual evidence retrieval

Recall = percentage of all 200 questions whose ground-truth image is among the retrieved images, with no fixed K. Independent of answer correctness. The agentic system is not evaluated.

## Table 1. Recall, % (hits / total)

| Approach | Model | DB15K Point | DB15K Filtering | FB15K-237 Point | FB15K-237 Filtering |
|---|---|---:|---:|---:|---:|
| FiF-RAG | GPT-6 Luna | 82.5 (165/200) | 84.0 (168/200) | 68.0 (136/200) | 73.5 (147/200) |
| FiF-RAG | Mistral Small 3.2 | 44.0 (88/200) | 23.0 (46/200) | 32.0 (64/200) | 16.0 (32/200) |
| Query-Driven RAG | GPT-6 Luna | 65.5 (131/200) | 62.5 (125/200) | 52.5 (105/200) | 53.0 (106/200) |
| Query-Driven RAG | Mistral Small 3.2 | 58.0 (116/200) | 50.0 (100/200) | 37.5 (75/200) | 47.0 (94/200) |
| Text-to-SQL (DuckDB) | GPT-6 Luna | 61.5 (123/200) | 82.0 (164/200) | 57.5 (115/200) | 57.5 (115/200) |
| Text-to-SQL (DuckDB) | Mistral Small 3.2 | 1.5 (3/200) | 1.5 (3/200) | 0.5 (1/200) | 2.0 (4/200) |

## Table 2. Average number of distinct retrieved images per question

| Approach | Model | DB15K Point | DB15K Filtering | FB15K-237 Point | FB15K-237 Filtering |
|---|---|---:|---:|---:|---:|
| FiF-RAG | GPT-6 Luna | 7.71 | 5.99 | 7.20 | 6.21 |
| FiF-RAG | Mistral Small 3.2 | 6.08 | 4.59 | 5.79 | 3.69 |
| Query-Driven RAG | GPT-6 Luna | 4.68 | 4.45 | 4.75 | 4.78 |
| Query-Driven RAG | Mistral Small 3.2 | 8.14 | 8.78 | 12.09 | 9.21 |
| Text-to-SQL (DuckDB) | GPT-6 Luna | 0.68 | 0.85 | 0.66 | 0.62 |
| Text-to-SQL (DuckDB) | Mistral Small 3.2 | 0.20 | 0.17 | 0.14 | 0.10 |

## Table 3. Questions with no retrieved image (count as misses)

| Approach | Model | DB15K Point | DB15K Filtering | FB15K-237 Point | FB15K-237 Filtering |
|---|---|---:|---:|---:|---:|
| FiF-RAG | GPT-6 Luna | 0/200 | 0/200 | 0/200 | 2/200 |
| FiF-RAG | Mistral Small 3.2 | 15/200 | 20/200 | 7/200 | 35/200 |
| Query-Driven RAG | GPT-6 Luna | 0/200 | 0/200 | 0/200 | 0/200 |
| Query-Driven RAG | Mistral Small 3.2 | 0/200 | 0/200 | 0/200 | 0/200 |
| Text-to-SQL (DuckDB) | GPT-6 Luna | 64/200 | 29/200 | 69/200 | 75/200 |
| Text-to-SQL (DuckDB) | Mistral Small 3.2 | 159/200 | 166/200 | 172/200 | 179/200 |

Retrieved images: Text-to-SQL = the one image selected by `llm_first`; Query-Driven RAG = all image nodes in the initial graph; FiF-RAG = all images given to the answering model. The sets differ in size and pipeline stage, so read Recall together with Table 2.

Images are matched by exact identity (image folder and file name); a duplicate picture stored under another name does not count.

DB15K Point, Text-to-SQL, GPT-6 Luna is a conservative estimate: in four questions (00116, 00159, 00180, 00192) an image was selected but not recorded, and all four count as misses. If all four were hits, Recall would be 63.5% instead of 61.5%.
