-- Step 3: LLM review and repair.

ALTER TABLE claim
  ADD COLUMN mlp_verdict VARCHAR(30) NULL COMMENT 'verdict before LLM review',
  ADD COLUMN explanation TEXT        NULL COMMENT 'why, citing evidence [1], [2]';