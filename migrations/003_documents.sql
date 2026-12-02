-- Step 4: documents as an evidence source.
-- The new document and document_chunk tables are created by setup_db.py
-- through SQLAlchemy create_all. This file only adds columns to existing tables.

ALTER TABLE verification_task
  ADD COLUMN document_id BIGINT NULL COMMENT 'set when verifying against an uploaded document';

ALTER TABLE evidence
  ADD COLUMN chunk_id BIGINT NULL COMMENT 'document chunk used as evidence',
  ADD COLUMN page     INT    NULL COMMENT 'page number in the document';