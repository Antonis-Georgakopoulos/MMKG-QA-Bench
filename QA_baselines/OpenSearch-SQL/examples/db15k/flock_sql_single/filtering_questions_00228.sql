-- filtering_questions_00228: "A bright, mostly white portrait shows a woman with long, side-parted b ..."
-- Full question is in the Flock prompts below. Golden answer: United_Kingdom.
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH rel AS (                               -- person -> residence
    SELECT t.head AS src, t.tail AS dst
    FROM entity_triples t JOIN relations r ON r.uri = t.relation
    WHERE r.name = 'residence'
),
attr AS (                                   -- place -> latitude
    SELECT entity, value_num
    FROM numerical_triples
    WHERE attribute = 'http://www.w3.org/2003/01/geo/wgs84_pos#lat' AND value_num IS NOT NULL
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of people with a residence that has a latitude
    SELECT DISTINCT i.entity, i.path
    FROM images i
    JOIN rel ON rel.src = i.entity
    WHERE rel.dst IN (SELECT entity FROM attr)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A bright, mostly white portrait shows a woman with long, side-parted blonde hair looking to the left, wearing a strapless top patterned with black-and-white graphic motifs, with cropped dark-clothed figures at the edges. Which places listed as this woman''s residences have a latitude greater than 51.49?"
Do not answer the question. Only check the visual features the question describes: does this image match that visual description? Answer true only if it clearly matches.',
         'context_columns': [{'data': path, 'type': 'image'}]}
    ) AS is_match
    FROM candidates
),
filtered AS MATERIALIZED (                  -- first pass: images that match
    SELECT entity, path FROM scored WHERE is_match
),
picked AS MATERIALIZED (                    -- second pass: Flock picks the single best image
    SELECT llm_first(
        {'model_name': 'vision'},
        {'prompt': 'Question: "A bright, mostly white portrait shows a woman with long, side-parted blonde hair looking to the left, wearing a strapless top patterned with black-and-white graphic motifs, with cropped dark-clothed figures at the edges. Which places listed as this woman''s residences have a latitude greater than 51.49?"
Do not answer the question. Select the image that is most closely related to the visual description in the question, considering only the visual features it describes.',
         'context_columns': [{'data': path, 'name': 'path', 'type': 'image'}]}
    ) AS pick
    FROM filtered
),
matched AS (
    SELECT f.entity, f.path
    FROM filtered f, picked p
    -- llm_first returns the chosen row's context columns as JSON:
    -- [{"data": ["<path>"], "name": "path", "type": "image"}]
    WHERE f.path = p.pick ->> '$[0].data[0]'
)
SELECT DISTINCT e.name AS place           -- the filtering condition is plain SQL
FROM matched m
JOIN rel ON rel.src = m.entity
JOIN attr a ON a.entity = rel.dst
JOIN entities e ON e.uri = rel.dst
WHERE a.value_num > 51.49;
