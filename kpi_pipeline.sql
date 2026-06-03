-- ============================================================
-- Renewable Energy Adoption KPI Pipeline
-- Author: Anushka Kedar | GitHub Portfolio Project
-- Database: PostgreSQL 14+
-- Description: Automated KPI aggregation, YoY analysis,
--              policy effectiveness ranking, and data validation
-- ============================================================

-- ─────────────────────────────────────────────
-- 0. TABLE SETUP (run once)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS energy_adoption (
    id                      SERIAL PRIMARY KEY,
    region                  VARCHAR(50),
    year                    INT,
    avg_household_income    NUMERIC(10,2),
    electricity_price_kwh   NUMERIC(6,4),
    solar_incentive_usd     NUMERIC(10,2),
    policy_type             VARCHAR(50),
    urbanization_rate       NUMERIC(5,4),
    avg_sunshine_hours      NUMERIC(7,2),
    population_density      NUMERIC(8,2),
    prior_year_adoption_rate NUMERIC(6,4),
    unemployment_rate       NUMERIC(5,4),
    grid_reliability_score  NUMERIC(5,2),
    ev_adoption_rate        NUMERIC(6,4),
    education_index         NUMERIC(5,4),
    adoption_rate           NUMERIC(6,4)
);

-- ─────────────────────────────────────────────
-- 1. REGIONAL KPI AGGREGATION
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_regional_kpis AS
SELECT
    region,
    year,
    COUNT(*)                                    AS total_records,
    ROUND(AVG(adoption_rate)::NUMERIC, 4)       AS avg_adoption_rate,
    ROUND(MAX(adoption_rate)::NUMERIC, 4)       AS max_adoption_rate,
    ROUND(MIN(adoption_rate)::NUMERIC, 4)       AS min_adoption_rate,
    ROUND(STDDEV(adoption_rate)::NUMERIC, 4)    AS stddev_adoption,
    ROUND(AVG(solar_incentive_usd)::NUMERIC, 2) AS avg_incentive_usd,
    ROUND(AVG(electricity_price_kwh)::NUMERIC, 4) AS avg_price_kwh,
    ROUND(AVG(avg_household_income)::NUMERIC, 2)  AS avg_income
FROM energy_adoption
GROUP BY region, year
ORDER BY region, year;

-- ─────────────────────────────────────────────
-- 2. YEAR-OVER-YEAR GROWTH WITH LAG()
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_yoy_growth AS
WITH base AS (
    SELECT
        region,
        year,
        ROUND(AVG(adoption_rate)::NUMERIC, 4) AS avg_adoption_rate
    FROM energy_adoption
    GROUP BY region, year
),
lagged AS (
    SELECT
        region,
        year,
        avg_adoption_rate,
        LAG(avg_adoption_rate) OVER (
            PARTITION BY region
            ORDER BY year
        ) AS prior_year_rate
    FROM base
)
SELECT
    region,
    year,
    avg_adoption_rate,
    prior_year_rate,
    ROUND(
        ((avg_adoption_rate - prior_year_rate) / NULLIF(prior_year_rate, 0) * 100)::NUMERIC,
        2
    ) AS yoy_pct_change,
    CASE
        WHEN avg_adoption_rate > prior_year_rate THEN '▲ Growth'
        WHEN avg_adoption_rate < prior_year_rate THEN '▼ Decline'
        ELSE '→ Stable'
    END AS trend_label
FROM lagged
ORDER BY region, year;

-- ─────────────────────────────────────────────
-- 3. POLICY EFFECTIVENESS RANKING
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_policy_effectiveness AS
SELECT
    policy_type,
    COUNT(*)                                        AS sample_size,
    ROUND(AVG(adoption_rate)::NUMERIC, 4)           AS avg_adoption_rate,
    ROUND(AVG(adoption_rate)::NUMERIC, 4) -
        AVG(AVG(adoption_rate)::NUMERIC) OVER ()    AS vs_global_avg,
    RANK() OVER (
        ORDER BY AVG(adoption_rate) DESC
    )                                               AS effectiveness_rank,
    ROUND(AVG(solar_incentive_usd)::NUMERIC, 2)     AS avg_incentive_usd,
    ROUND(
        (AVG(adoption_rate) /
         NULLIF(AVG(solar_incentive_usd), 0) * 1000)::NUMERIC, 4
    )                                               AS adoption_per_1k_incentive
FROM energy_adoption
GROUP BY policy_type
ORDER BY effectiveness_rank;

-- ─────────────────────────────────────────────
-- 4. INCENTIVE ROI ANALYSIS BY TIER
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_incentive_roi AS
SELECT
    incentive_tier,
    COUNT(*)                                        AS record_count,
    ROUND(AVG(adoption_rate)::NUMERIC, 4)           AS avg_adoption_rate,
    ROUND(AVG(solar_incentive_usd)::NUMERIC, 2)     AS avg_incentive_usd,
    ROUND(
        (AVG(adoption_rate) /
         NULLIF(AVG(solar_incentive_usd), 0) * 1000)::NUMERIC, 4
    )                                               AS roi_per_1k_invested,
    ROUND(AVG(avg_household_income)::NUMERIC, 2)    AS avg_household_income
FROM (
    SELECT *,
        CASE
            WHEN solar_incentive_usd < 1000  THEN 'Tier 1: Low (<$1K)'
            WHEN solar_incentive_usd < 2500  THEN 'Tier 2: Mid ($1K–$2.5K)'
            WHEN solar_incentive_usd < 4000  THEN 'Tier 3: High ($2.5K–$4K)'
            ELSE                                  'Tier 4: Premium (>$4K)'
        END AS incentive_tier
    FROM energy_adoption
) t
GROUP BY incentive_tier
ORDER BY incentive_tier;

-- ─────────────────────────────────────────────
-- 5. TOP PERFORMING REGIONS (ROLLING 3-YEAR)
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_rolling_performance AS
SELECT
    region,
    year,
    ROUND(AVG(adoption_rate)::NUMERIC, 4) AS annual_avg,
    ROUND(AVG(AVG(adoption_rate)::NUMERIC) OVER (
        PARTITION BY region
        ORDER BY year
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 4)                                 AS rolling_3yr_avg,
    RANK() OVER (
        PARTITION BY year
        ORDER BY AVG(adoption_rate) DESC
    )                                     AS annual_rank
FROM energy_adoption
GROUP BY region, year
ORDER BY year, annual_rank;

-- ─────────────────────────────────────────────
-- 6. INCOME SEGMENT ANALYSIS
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_income_segments AS
SELECT
    income_segment,
    region,
    COUNT(*)                                        AS record_count,
    ROUND(AVG(adoption_rate)::NUMERIC, 4)           AS avg_adoption_rate,
    ROUND(AVG(solar_incentive_usd)::NUMERIC, 2)     AS avg_incentive,
    ROUND(AVG(education_index)::NUMERIC, 4)         AS avg_education_index,
    ROUND(AVG(ev_adoption_rate)::NUMERIC, 4)        AS avg_ev_adoption
FROM (
    SELECT *,
        CASE
            WHEN avg_household_income < 40000  THEN 'Low Income'
            WHEN avg_household_income < 80000  THEN 'Middle Income'
            WHEN avg_household_income < 110000 THEN 'Upper-Middle'
            ELSE                                    'High Income'
        END AS income_segment
    FROM energy_adoption
) t
GROUP BY income_segment, region
ORDER BY income_segment, avg_adoption_rate DESC;

-- ─────────────────────────────────────────────
-- 7. DATA VALIDATION CHECKS
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_data_quality_report AS
SELECT
    'Total Records'             AS check_name,
    COUNT(*)::TEXT              AS result,
    CASE WHEN COUNT(*) > 0 THEN 'PASS' ELSE 'FAIL' END AS status
FROM energy_adoption

UNION ALL

SELECT
    'Null Adoption Rates',
    COUNT(*)::TEXT,
    CASE WHEN COUNT(*) = 0 THEN 'PASS' ELSE 'WARN' END
FROM energy_adoption
WHERE adoption_rate IS NULL

UNION ALL

SELECT
    'Out-of-Range Adoption Rates',
    COUNT(*)::TEXT,
    CASE WHEN COUNT(*) = 0 THEN 'PASS' ELSE 'FAIL' END
FROM energy_adoption
WHERE adoption_rate < 0 OR adoption_rate > 1

UNION ALL

SELECT
    'Negative Incentive Values',
    COUNT(*)::TEXT,
    CASE WHEN COUNT(*) = 0 THEN 'PASS' ELSE 'FAIL' END
FROM energy_adoption
WHERE solar_incentive_usd < 0

UNION ALL

SELECT
    'Invalid Year Range',
    COUNT(*)::TEXT,
    CASE WHEN COUNT(*) = 0 THEN 'PASS' ELSE 'WARN' END
FROM energy_adoption
WHERE year < 2000 OR year > 2030

UNION ALL

SELECT
    'Null Regions',
    COUNT(*)::TEXT,
    CASE WHEN COUNT(*) = 0 THEN 'PASS' ELSE 'FAIL' END
FROM energy_adoption
WHERE region IS NULL;

-- ─────────────────────────────────────────────
-- 8. FINAL STAKEHOLDER SUMMARY REPORT
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW vw_stakeholder_summary AS
SELECT
    ea.region,
    ea.year,
    rk.avg_adoption_rate,
    rk.avg_incentive_usd,
    yoy.yoy_pct_change,
    yoy.trend_label,
    rp.rolling_3yr_avg,
    rp.annual_rank,
    pe.effectiveness_rank  AS best_policy_rank
FROM vw_regional_kpis rk
JOIN vw_yoy_growth     yoy ON rk.region = yoy.region AND rk.year = yoy.year
JOIN vw_rolling_performance rp ON rk.region = rp.region AND rk.year = rp.year
LEFT JOIN (
    SELECT DISTINCT policy_type, effectiveness_rank
    FROM vw_policy_effectiveness
) pe ON TRUE
JOIN energy_adoption ea ON ea.region = rk.region AND ea.year = rk.year
GROUP BY ea.region, ea.year, rk.avg_adoption_rate, rk.avg_incentive_usd,
         yoy.yoy_pct_change, yoy.trend_label, rp.rolling_3yr_avg,
         rp.annual_rank, pe.effectiveness_rank
ORDER BY ea.region, ea.year;

-- ─────────────────────────────────────────────
-- RUN PIPELINE
-- ─────────────────────────────────────────────
SELECT 'Running KPI Pipeline...' AS status;
SELECT * FROM vw_data_quality_report;
SELECT * FROM vw_regional_kpis ORDER BY region, year;
SELECT * FROM vw_yoy_growth ORDER BY region, year;
SELECT * FROM vw_policy_effectiveness;
SELECT * FROM vw_incentive_roi;
SELECT * FROM vw_rolling_performance;
SELECT * FROM vw_income_segments;
