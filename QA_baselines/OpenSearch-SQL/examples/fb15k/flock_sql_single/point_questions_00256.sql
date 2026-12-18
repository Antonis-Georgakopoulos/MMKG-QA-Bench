-- point_questions_00256: "The map shows a black-outlined region coloured pale yellow o... What is the calling code of the country to which the city associated with this map belongs"
-- Golden answer: 374. Pipeline: SQL pre-filter -> llm_filter (rough match) -> llm_first (single best image).
WITH
city_country AS (                          -- the specific city -> country relation
    SELECT head AS city, tail AS country    -- (not the generic /location/location/contains)
    FROM entity_triples
    WHERE relation = '/base/biblioness/bibs_location/country'
),
calling_codes AS (                         -- country -> calling code (numeric attribute)
    SELECT entity AS country, value_num
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/location.country.calling_code'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: images of cities whose country has a calling code
    FROM images i
    JOIN city_country c  ON c.city = i.entity
    JOIN calling_codes k ON k.country = c.country
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "The map shows a black-outlined region coloured pale yellow on the left and orange with yellow patches on the right, surrounded by grey, with a large bright-blue area in the upper left and a smaller blue area near the bottom. What is the calling code of the country to which the city associated with this map belongs?"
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
        {'prompt': 'Question: "The map shows a black-outlined region coloured pale yellow on the left and orange with yellow patches on the right, surrounded by grey, with a large bright-blue area in the upper left and a smaller blue area near the bottom. What is the calling code of the country to which the city associated with this map belongs?"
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
SELECT DISTINCT CAST(k.value_num AS INTEGER) AS calling_code   -- stored as 374.0 -> 374
FROM matched m
JOIN city_country c  ON c.city = m.entity
JOIN calling_codes k ON k.country = c.country;
