-- Queries over outputs/results.db (SQLite).  sqlite3 outputs/results.db < sql/analysis.sql

-- 1. Group structure per company from the latest run of each method
WITH latest AS (
    SELECT method, MAX(run_id) AS run_id FROM runs GROUP BY method
)
SELECT r.method, e.company, e.relation, COUNT(*) AS entities,
       ROUND(AVG(e.ownership_pct), 1) AS avg_ownership_pct
FROM entities e
JOIN latest r ON r.run_id = e.run_id
GROUP BY r.method, e.company, e.relation
ORDER BY e.company, r.method, e.relation;

-- 2. RAG vs baseline accuracy, latest run of each
SELECT ru.method, s.company, s.precision, s.recall, s.f1, s.relation_accuracy
FROM scores s
JOIN runs ru ON ru.run_id = s.run_id
WHERE s.run_id IN (SELECT MAX(run_id) FROM runs GROUP BY method)
ORDER BY s.company, ru.method;

-- 3. Data quality: answers the hallucination guard could not find in the report text
SELECT e.run_id, e.company, e.entity_name, e.page
FROM entities e
WHERE e.verified = 0
ORDER BY e.run_id DESC, e.company;

-- 4. Data quality: missing country or ownership, by method
SELECT ru.method,
       COUNT(*) AS entities,
       ROUND(100.0 * SUM(e.country IS NULL) / COUNT(*), 1) AS pct_missing_country,
       ROUND(100.0 * SUM(e.ownership_pct IS NULL) / COUNT(*), 1) AS pct_missing_ownership
FROM entities e
JOIN runs ru ON ru.run_id = e.run_id
GROUP BY ru.method;

-- 5. Overseas footprint: entities outside India per company
SELECT company, country, COUNT(*) AS entities
FROM entities
WHERE country IS NOT NULL AND country <> 'India'
  AND run_id = (SELECT MAX(run_id) FROM runs WHERE method = 'rag')
GROUP BY company, country
ORDER BY entities DESC;
