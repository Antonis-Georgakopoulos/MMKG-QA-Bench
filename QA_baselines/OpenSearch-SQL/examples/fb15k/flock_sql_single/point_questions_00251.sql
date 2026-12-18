-- point_questions_00251: "A three-panel collage shows pale castle buildings with steep... In what year was the person whose recorded place of death is the region represented by thi"
-- Golden answer: 1914. Pipeline: SQL pre-filter -> llm_filter (rough match) -> llm_first (single best image).
WITH
died_in AS (                               -- person -> place of death (the image shows the place, the tail)
    SELECT head AS person, tail AS place
    FROM entity_triples
    WHERE relation = '/people/deceased_person/place_of_death'
),
birth_dates AS (                           -- person -> date of birth (fractional year)
    SELECT entity AS person, value_num
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/people.person.date_of_birth'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: places of death of people with a birth date
    FROM images i
    JOIN died_in d     ON d.place = i.entity
    JOIN birth_dates b ON b.person = d.person
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A three-panel collage shows pale castle buildings with steep gray roofs around a sandy courtyard, round stone towers beside a green moat crossed by an arched stone bridge, and a long pale facade with an exterior staircase. In what year was the person whose recorded place of death is the region represented by this collage born?"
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
        {'prompt': 'Question: "A three-panel collage shows pale castle buildings with steep gray roofs around a sandy courtyard, round stone towers beside a green moat crossed by an arched stone bridge, and a long pale facade with an exterior staircase. In what year was the person whose recorded place of death is the region represented by this collage born?"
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
SELECT DISTINCT CAST(FLOOR(b.value_num) AS INTEGER) AS birth_year   -- fractional year -> year
FROM matched m
JOIN died_in d     ON d.place = m.entity
JOIN birth_dates b ON b.person = d.person;
