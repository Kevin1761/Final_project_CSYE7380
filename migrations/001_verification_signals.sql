-- Step 1: store verification signals.
-- Run once against the Verity database, e.g.:
--   mysql -u <user> -p <database> < migrations/001_verification_signals.sql

ALTER TABLE evidence
  ADD COLUMN llm_relation      VARCHAR(30) NULL COMMENT 'verdict written by the LLM during web search',
  ADD COLUMN source_passage    TEXT        NULL COMMENT 'original passage NLI was run on',
  ADD COLUMN quote_match       FLOAT       NULL COMMENT '0-1 fidelity of LLM quote to the source page',
  ADD COLUMN nli_entailment    FLOAT       NULL,
  ADD COLUMN nli_neutral       FLOAT       NULL,
  ADD COLUMN nli_contradiction FLOAT       NULL,
  ADD COLUMN numeric_status    VARCHAR(20) NULL COMMENT 'no_numbers | match | conflict | not_found';

ALTER TABLE claim
  ADD COLUMN features      JSON        NULL COMMENT 'feature vector for the Step 2 MLP',
  ADD COLUMN verify_method VARCHAR(20) NULL COMMENT 'rules | mlp | llm';
