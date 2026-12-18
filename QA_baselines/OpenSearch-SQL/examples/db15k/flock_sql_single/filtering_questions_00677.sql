-- filtering_questions_00677: "A portrait against a black background shows four smiling young men wit ..."
-- Full question is in the Flock prompts below. Golden answer: John_Lennon, Paul_McCartney, Ringo_Starr.
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH rel AS (                               -- band -> former member
    SELECT t.head AS src, t.tail AS dst
    FROM entity_triples t JOIN relations r ON r.uri = t.relation
    WHERE r.name = 'formerBandMember'
),
attr AS (                                   -- member -> active years start year
    SELECT entity, value_num
    FROM numerical_triples
    WHERE attribute = 'http://dbpedia.org/ontology/activeYearsStartYear' AND value_num IS NOT NULL
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of bands whose former members have an active-years start year
    SELECT DISTINCT i.entity, i.path
    FROM images i
    JOIN rel ON rel.src = i.entity
    WHERE rel.dst IN (SELECT entity FROM attr)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A portrait against a black background shows four smiling young men with dark, rounded hairstyles, wearing dark suits and white shirts, arranged with one at the upper centre, one on the left, one in the centre foreground, and one at the lower right. Which former members of the band pictured began their active years in 1957?"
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
        {'prompt': 'Question: "A portrait against a black background shows four smiling young men with dark, rounded hairstyles, wearing dark suits and white shirts, arranged with one at the upper centre, one on the left, one in the centre foreground, and one at the lower right. Which former members of the band pictured began their active years in 1957?"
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
SELECT DISTINCT e.name AS member           -- the filtering condition is plain SQL
FROM matched m
JOIN rel ON rel.src = m.entity
JOIN attr a ON a.entity = rel.dst
JOIN entities e ON e.uri = rel.dst
WHERE a.value_num = 1957;
