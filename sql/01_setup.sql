-- =====================================================================
-- Text Insights Studio — OPTIONAL Snowflake setup (Cortex AI + table import)
-- The app runs fully without Snowflake. Run this only to enable Cortex
-- engines from Streamlit Community Cloud. Review with your Snowflake admin.
-- Requires: ACCOUNTADMIN (or SECURITYADMIN + SYSADMIN) for setup.
-- =====================================================================

USE ROLE ACCOUNTADMIN;

-- 1. Least-privilege role and warehouse --------------------------------
CREATE ROLE IF NOT EXISTS TIS_APP_ROLE COMMENT = 'Text Insights Studio app role';
CREATE WAREHOUSE IF NOT EXISTS TIS_WH
  WAREHOUSE_SIZE = XSMALL AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE
  COMMENT = 'Text Insights Studio queries and Cortex calls';
GRANT USAGE, OPERATE ON WAREHOUSE TIS_WH TO ROLE TIS_APP_ROLE;

-- Cortex AI functions (AI_SENTIMENT, AI_CLASSIFY, AI_EMBED, AI_COMPLETE)
GRANT DATABASE ROLE SNOWFLAKE.CORTEX_USER TO ROLE TIS_APP_ROLE;

-- 2. Working database: temporary tables for batch Cortex calls and
--    optional, explicitly-authorised result persistence.
CREATE DATABASE IF NOT EXISTS TIS_DB;
CREATE SCHEMA IF NOT EXISTS TIS_DB.APP;
CREATE SCHEMA IF NOT EXISTS TIS_DB.RESULTS DATA_RETENTION_TIME_IN_DAYS = 1;
GRANT USAGE ON DATABASE TIS_DB TO ROLE TIS_APP_ROLE;
GRANT USAGE, CREATE TABLE ON SCHEMA TIS_DB.APP TO ROLE TIS_APP_ROLE;      -- temp tables
GRANT USAGE, CREATE TABLE ON SCHEMA TIS_DB.RESULTS TO ROLE TIS_APP_ROLE;  -- saved results

-- 3. Source data the app may import (repeat per authorised table/view).
--    Grant SELECT only on curated, de-identified views where possible.
-- GRANT USAGE ON DATABASE HR_DB TO ROLE TIS_APP_ROLE;
-- GRANT USAGE ON SCHEMA HR_DB.SURVEYS TO ROLE TIS_APP_ROLE;
-- GRANT SELECT ON VIEW HR_DB.SURVEYS.ENGAGEMENT_COMMENTS_V TO ROLE TIS_APP_ROLE;

-- 4. Service user for Streamlit Community Cloud --------------------------
CREATE USER IF NOT EXISTS TIS_SERVICE_USER
  TYPE = SERVICE
  DEFAULT_ROLE = TIS_APP_ROLE
  DEFAULT_WAREHOUSE = TIS_WH
  DEFAULT_NAMESPACE = TIS_DB.APP
  COMMENT = 'Text Insights Studio (Streamlit Community Cloud)';
GRANT ROLE TIS_APP_ROLE TO USER TIS_SERVICE_USER;

-- Programmatic access tokens (PATs) require the user to be subject to a network
-- policy by default. Streamlit Community Cloud does not publish fixed egress IPs, so
-- either (a) attach a network policy that allows its current egress ranges, or
-- (b) use this authentication policy, which removes the requirement for THIS user
-- only (any network policy that is attached is still enforced). Option (b) is a
-- security trade-off: protect the token, use a short expiry, and rotate it.
CREATE AUTHENTICATION POLICY IF NOT EXISTS TIS_DB.APP.TIS_PAT_POLICY
  AUTHENTICATION_METHODS = ('PROGRAMMATIC_ACCESS_TOKEN')
  PAT_POLICY = (NETWORK_POLICY_EVALUATION = ENFORCED_NOT_REQUIRED)
  COMMENT = 'PAT-only login for the Text Insights Studio service user';
ALTER USER TIS_SERVICE_USER SET AUTHENTICATION POLICY TIS_DB.APP.TIS_PAT_POLICY;

-- Token restricted to the app role; copy token_secret from the output into
-- Community Cloud secrets as `password`. It is shown only once.
ALTER USER TIS_SERVICE_USER ADD PROGRAMMATIC ACCESS TOKEN TIS_APP_TOKEN
  ROLE_RESTRICTION = 'TIS_APP_ROLE'
  DAYS_TO_EXPIRY = 30
  COMMENT = 'Streamlit Community Cloud';

-- 5. Cross-region inference (only if the chosen LLMs are not in your region) --
-- ALTER ACCOUNT SET CORTEX_ENABLED_CROSS_REGION = 'ANY_REGION';

-- 6. Cost guardrail (warehouse credits only — Cortex AI Function token charges are
--    billed separately; monitor them with CORTEX_FUNCTIONS_USAGE_HISTORY, see 02).
CREATE RESOURCE MONITOR IF NOT EXISTS TIS_MONITOR WITH CREDIT_QUOTA = 20
  FREQUENCY = MONTHLY START_TIMESTAMP = IMMEDIATELY
  TRIGGERS ON 80 PERCENT DO NOTIFY ON 100 PERCENT DO SUSPEND;
ALTER WAREHOUSE TIS_WH SET RESOURCE_MONITOR = TIS_MONITOR;
