-- point_questions_00245: "The photograph shows a tree-lined red-brick sidewalk with pe... In which county is the city associated with this photograph located?"
-- Golden answer: Middlesex County, Massachusetts. Pipeline: SQL pre-filter -> llm_filter (rough match) -> llm_first (single best image).
WITH
city_county AS (                           -- the specific city -> county relation
    SELECT head AS city, tail AS county     -- (not the generic /location/location/contains, which covers
    FROM entity_triples                     --  almost every place and would make ~10x more candidates)
    WHERE relation = '/location/hud_county_place/county'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: images of cities that lie in a county
    FROM images i
    JOIN city_county c ON c.city = i.entity
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "The photograph shows a tree-lined red-brick sidewalk with pedestrians, parked cars beside blue-awning storefronts across the street, and a glass-fronted shop along the right edge. In which county is the city associated with this photograph located?"
Do not answer the question. Only check the visual features the question describes: does this image match that visual description? Answer true only if it clearly matches.',
         'context_columns': [{'data': path, 'type': 'image'}]}
    ) AS is_match
    FROM candidates
),
filtered AS MATERIALIZED (                  -- first pass: images that roughly match
    SELECT entity, path FROM scored WHERE is_match
),
picked AS MATERIALIZED (                    -- second pass: Flock picks the single best image
    SELECT llm_first(
        {'model_name': 'vision'},
        {'prompt': 'Question: "The photograph shows a tree-lined red-brick sidewalk with pedestrians, parked cars beside blue-awning storefronts across the street, and a glass-fronted shop along the right edge. In which county is the city associated with this photograph located?"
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
SELECT DISTINCT co.name AS county             -- only the value the question asks for
FROM matched m
JOIN city_county c ON c.city = m.entity
JOIN entities co   ON co.uri = c.county;
