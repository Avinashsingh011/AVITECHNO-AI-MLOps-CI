-- Open data/telemetry.db after running training.
SELECT COUNT(*) AS rows, ROUND(AVG(incident)*100,2) AS positive_pct FROM telemetry;
SELECT incident, COUNT(*) AS records, ROUND(AVG(cpu_pct),2) AS avg_cpu,
 ROUND(AVG(latency_ms),2) AS avg_latency FROM telemetry GROUP BY incident;
SELECT CASE WHEN cpu_pct >= 80 THEN 'high' ELSE 'normal' END AS cpu_band,
 COUNT(*) AS records, ROUND(AVG(incident)*100,2) AS incident_pct
 FROM telemetry GROUP BY cpu_band;
