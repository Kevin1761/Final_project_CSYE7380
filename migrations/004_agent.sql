-- Re-retrieval agent: record what it did for each claim.

ALTER TABLE claim
  ADD COLUMN agent_trace JSON NULL COMMENT 'steps of the re-retrieval agent, null when it did not run',
  ADD COLUMN searches    INT  NULL COMMENT 'evidence searches run for this claim';
