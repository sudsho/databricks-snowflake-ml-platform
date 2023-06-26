-- Delta table that the Model Serving endpoint auto-capture writes into.
-- Create in Unity Catalog before enabling auto_capture on the endpoint config.

CREATE TABLE IF NOT EXISTS telco_ml.churn.inference_log (
  request_id         STRING,
  request_ts         TIMESTAMP,
  model_name         STRING,
  model_version      STRING,
  request_payload    STRING,   -- json blob, parsed downstream
  response           STRING,   -- json blob
  prediction         DOUBLE,
  latency_ms         INT,
  status_code        INT
)
USING DELTA
PARTITIONED BY (DATE(request_ts));

-- Optional: view that pulls the top-level features out of the request payload for the
-- drift probe. Populated once we know the shape of the served pyfunc input.
CREATE OR REPLACE VIEW telco_ml.churn.inference_log_flat AS
SELECT
  request_ts,
  prediction,
  CAST(GET_JSON_OBJECT(request_payload, '$.avg_monthly_charge') AS DOUBLE) AS avg_monthly_charge,
  CAST(GET_JSON_OBJECT(request_payload, '$.tenure_months') AS INT) AS tenure_months,
  CAST(GET_JSON_OBJECT(request_payload, '$.complaint_count') AS INT) AS complaint_count
FROM telco_ml.churn.inference_log;
