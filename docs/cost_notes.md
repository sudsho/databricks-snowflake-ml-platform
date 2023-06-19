# Cost notes

Approximate monthly cost in an Azure Databricks + AWS-hosted Snowflake dev setup,
assuming a monthly refresh cadence and light on-demand scoring traffic.

## Snowflake

| Task                          | Warehouse | Runtime  | Credits |
|-------------------------------|-----------|----------|---------|
| Feature build (Snowpark)      | XS        | ~4 min   | ~0.07   |
| Training data pull            | S         | ~2 min   | ~0.07   |

At $2 per credit, that is under $0.30 per monthly run for compute. Storage of the
`FEATURES` schema is under 1 GB for 500k customers.

## Databricks

| Component                        | Size         | Notes                       |
|----------------------------------|--------------|-----------------------------|
| Job cluster (single node)        | DS3_v2       | 2 DBU/hr, ~15 min/run       |
| Model Serving                    | Small        | scale to zero after 30 min  |
| Feature Store + Delta storage    | ~2 GB        | negligible                  |

At $0.55/DBU jobs compute, the training run costs about $0.30. Serving spend depends on
QPS; at zero traffic the endpoint costs $0 because scale-to-zero is enabled.

## Total

Rough monthly total in dev: **$60 to $80**, dominated by the standing Databricks
workspace itself, not the pipeline. Production traffic will change this, but the
scale-to-zero endpoint makes idle periods free.

## Ways to reduce cost further

* Use `SnowparkPandas` if the warehouse is already warm from analytics jobs (reuse).
* Move the training job to spot instances (Databricks supports it, we did not turn it on
  to keep failure rates low during the initial launch).
* Cache the Feature Store read in the training notebook when re-running for hyperparam
  sweeps.
