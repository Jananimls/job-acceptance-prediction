SELECT * FROM job_placement LIMIT 10;

1. Academic scores vs placement
Average marks of Placed vs Not Placed
SELECT
    status,
    ROUND(CAST(AVG(ssc_percentage) AS NUMERIC), 1)    AS avg_ssc,
    ROUND(CAST(AVG(hsc_percentage) AS NUMERIC), 1)    AS avg_hsc,
    ROUND(CAST(AVG(degree_percentage) AS NUMERIC), 1) AS avg_degree
FROM job_placement
GROUP BY status;

Placement rate by academic band
SELECT
    academic_band,
    COUNT(*)                                  AS candidates,
    ROUND(AVG(placed * 1.0) * 100, 1)         AS placement_rate_pct
FROM job_placement
GROUP BY academic_band
ORDER BY CASE academic_band
             WHEN 'Low'    THEN 1
             WHEN 'Medium' THEN 2
             WHEN 'High'   THEN 3
         END;

2.Skills match vs interview performance
SELECT
    skill_match_level,
    COUNT(*) AS candidates,
    ROUND(CAST(AVG(interview_avg) AS NUMERIC), 1) AS avg_interview_score
FROM job_placement
GROUP BY skill_match_level
ORDER BY CASE skill_match_level
             WHEN 'Low'    THEN 1
             WHEN 'Medium' THEN 2
             WHEN 'High'   THEN 3
         END;

		 
3. Certification impact on acceptance
SELECT certifications_count,
       COUNT(*) AS candidates,
       ROUND((AVG(placed) * 100)::numeric, 1) AS placement_rate_pct
FROM job_placement
GROUP BY certifications_count
ORDER BY certifications_count;

4. Acceptance rate by company tier
SELECT company_tier,
       COUNT(*) AS candidates,
       ROUND((AVG(placed) * 100)::numeric, 1) AS acceptance_rate_pct
FROM job_placement
GROUP BY company_tier
ORDER BY company_tier;

5. Experience vs placement success
SELECT experience_category,
       COUNT(*) AS candidates,
       ROUND((AVG(placed) * 100)::numeric, 1) AS placement_rate_pct
FROM job_placement
GROUP BY experience_category
ORDER BY CASE experience_category WHEN 'Fresher' THEN 1 WHEN 'Junior' THEN 2 ELSE 3 END;

6. Interview score vs placement probability
SELECT interview_category,
       COUNT(*) AS candidates,
       ROUND(AVG(placement_score)::numeric, 1) AS avg_placement_probability
FROM job_placement
GROUP BY interview_category
ORDER BY CASE interview_category WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

7. Employability test score analysis
SELECT status,
       COUNT(*) AS candidates,
       ROUND(AVG(aptitude_score)::numeric, 1) AS avg_aptitude,
       ROUND(MIN(aptitude_score)::numeric, 1) AS min_aptitude,
       ROUND(MAX(aptitude_score)::numeric, 1) AS max_aptitude
FROM job_placement
GROUP BY status;

