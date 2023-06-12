import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("SNOWFLAKE_ACCOUNT", "xy12345.us-east-1")
os.environ.setdefault("SNOWFLAKE_USER", "svc_test")
os.environ.setdefault("SNOWFLAKE_PASSWORD", "test")
os.environ.setdefault("SNOWFLAKE_ROLE", "ML_ENGINEER")
os.environ.setdefault("SNOWFLAKE_WAREHOUSE", "ML_WH_XS")
os.environ.setdefault("SNOWFLAKE_DATABASE", "TELCO")
os.environ.setdefault("SNOWFLAKE_SCHEMA", "RAW")
os.environ.setdefault("DATABRICKS_HOST", "https://adb-test.example")
os.environ.setdefault("DATABRICKS_TOKEN", "dapi-test-token")
