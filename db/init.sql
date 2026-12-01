-- Runs once when the database volume is first created.
-- Enable pgvector now so step 3 (RAG) needs no migration.
CREATE EXTENSION IF NOT EXISTS vector;
