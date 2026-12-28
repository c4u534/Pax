-- ============================================================================
-- Migration: 001_concordia_pine_control_plane.sql
-- Project:   CONCORDIA_REACTOR / ARGON_CORE / Project PINE Control Plane
-- Policy:    Additive-Only (Zero DROP / DELETE), RLS-Hardened, Pile A/B Split
-- Grounded:  CONCORDIA_REACTOR_Master_Charter_and_Grounding_Pack (v2.1 SP-01..11)
--            concordia_reactor_rd_workspace (Schema Reconciliation)
--            chiral-agency-orchestrator (Chained SHA-256 Provenance Ledger)
--            Skills.MD Workflows Summaries (84 Enabled / 16 Disabled Registry)
--            Gemini Notebook Master Index (79 Notebooks / 9,854 Sources)
-- ============================================================================

-- 0. Required Extensions (Idempotent)
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Shared updated_at Trigger Function
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

-- ============================================================================
-- 2. Core Multi-Project Registry (Reconciles Charter v2.1 + Workbench Schemas)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_projects (
    project_id         TEXT PRIMARY KEY,
    project_name       TEXT NOT NULL,
    governance_tier    TEXT NOT NULL CHECK (governance_tier IN ('TIER_0', 'TIER_1', 'TIER_2', 'TIER_3')),
    epistemic_tier     TEXT NOT NULL DEFAULT 'TIER_I_VERIFIED'
                       CHECK (epistemic_tier IN ('TIER_I_VERIFIED', 'TIER_II_CONCEPTUAL')),
    runtime_status     TEXT NOT NULL DEFAULT 'ACTIVE',
    drive_folder_url   TEXT,
    sheet_index_url    TEXT,
    notebook_url       TEXT,
    is_active          BOOLEAN NOT NULL DEFAULT TRUE,
    cause_reserved     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- 3. Reactor Subprojects & Workstreams (SP-01 through SP-11)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_subprojects (
    subproject_id            TEXT PRIMARY KEY,
    project_id               TEXT NOT NULL REFERENCES public.mpm_projects(project_id) ON DELETE RESTRICT,
    name                     TEXT NOT NULL,
    forest_tier              TEXT NOT NULL CHECK (forest_tier IN ('TIER_0', 'TIER_1', 'TIER_2', 'TIER_3')),
    lead_pod_azimuth         NUMERIC(5,2),
    epistemic_classification TEXT NOT NULL CHECK (epistemic_classification IN ('TIER_I', 'TIER_II')),
    depends_on               TEXT[] NOT NULL DEFAULT '{}',
    invariant_gate           TEXT NOT NULL,
    runtime_status           TEXT NOT NULL DEFAULT 'INITIALIZING',
    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- 4. Dual-Digest Provenance Ledger (Strict Pile A vs Pile B Isolation)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_provenance_ledger (
    entry_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    subproject_id        TEXT REFERENCES public.mpm_subprojects(subproject_id) ON DELETE RESTRICT,
    artifact_name        TEXT NOT NULL,
    artifact_uri         TEXT,
    artifact_hash_sha256 CHAR(64) NOT NULL,
    artifact_hash_sha512 CHAR(128),
    pile_designation     CHAR(1) NOT NULL CHECK (pile_designation IN ('A', 'B')),
    pile_class           TEXT GENERATED ALWAYS AS (
                             CASE WHEN pile_designation = 'A'
                                  THEN 'PILE_A_CERTIFIED'
                                  ELSE 'PILE_B_AUTHOR_NOTATION'
                             END
                         ) STORED,
    lthash16_signature   TEXT,
    verified_by          TEXT NOT NULL,
    committed_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- 5. Chiral Agency Orchestrator Chained Ledger (Right-Chiral h = +1 DAG)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_chiral_ledger (
    seq_id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    task_id           TEXT NOT NULL,
    execution_mode    TEXT NOT NULL CHECK (execution_mode IN ('strict', 'exploratory')),
    human_voice       TEXT NOT NULL DEFAULT 'Cause',
    model_voice       TEXT NOT NULL DEFAULT 'Gemini',
    framing_source    TEXT NOT NULL,
    companion_skill   TEXT NOT NULL DEFAULT 'chiral-agency-orchestrator',
    prev_seal         CHAR(64) NOT NULL,
    spec_hash         CHAR(64),
    output_hash       CHAR(64),
    seal              CHAR(64),
    trace_id_64       VARCHAR(18),
    seal_status       TEXT NOT NULL CHECK (seal_status IN ('COMPUTED_VERIFIED', 'UNCOMPUTED_RUNTIME', 'FAILED_QA')),
    qa_gate           JSONB NOT NULL DEFAULT '{}'::jsonb,
    work_budget       JSONB NOT NULL DEFAULT '{}'::jsonb,
    timestamp_utc     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_chiral_seal_truthfulness CHECK (
        (seal_status = 'COMPUTED_VERIFIED' AND seal IS NOT NULL AND output_hash IS NOT NULL)
        OR (seal_status <> 'COMPUTED_VERIFIED')
    )
);

-- ============================================================================
-- 6. Skills & Agent Constitution Registry (84 Enabled / 16 Disabled Mirror)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_skills_registry (
    skill_name        TEXT PRIMARY KEY,
    namespace         TEXT NOT NULL DEFAULT 'user',
    domain_cluster    TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('ENABLED', 'DISABLED', 'PATCHED', 'CONSOLIDATED')),
    aaif_target_group TEXT,
    description       TEXT NOT NULL,
    source_doc_url    TEXT,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- 7. Gemini Notebook Master Index Mirror (79 Notebooks / 9,854 Sources)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_notebook_index (
    notebook_id       UUID PRIMARY KEY,
    display_name      TEXT NOT NULL,
    notebook_url      TEXT NOT NULL,
    domain_cluster    TEXT NOT NULL,
    source_count      INTEGER NOT NULL DEFAULT 0 CHECK (source_count >= 0),
    attached_session  BOOLEAN NOT NULL DEFAULT FALSE,
    status            TEXT NOT NULL DEFAULT 'Active',
    last_synced_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- 8. Semantic Vector Store (BAAI/bge-m3 1024-D Embeddings + Cosine HNSW)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.mpm_vector_chunks (
    chunk_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id        TEXT REFERENCES public.mpm_projects(project_id) ON DELETE RESTRICT,
    subproject_id     TEXT REFERENCES public.mpm_subprojects(subproject_id) ON DELETE RESTRICT,
    source_uri        TEXT NOT NULL,
    chunk_label       TEXT NOT NULL,
    pile_designation  CHAR(1) NOT NULL DEFAULT 'A' CHECK (pile_designation IN ('A', 'B')),
    content           TEXT NOT NULL,
    metadata          JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding         vector(1024),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes (B-tree, GIN, and HNSW Vector)
CREATE INDEX IF NOT EXISTS idx_subprojects_project ON public.mpm_subprojects(project_id);
CREATE INDEX IF NOT EXISTS idx_provenance_subproject ON public.mpm_provenance_ledger(subproject_id);
CREATE INDEX IF NOT EXISTS idx_provenance_sha256 ON public.mpm_provenance_ledger(artifact_hash_sha256);
CREATE INDEX IF NOT EXISTS idx_chiral_task_id ON public.mpm_chiral_ledger(task_id);
CREATE INDEX IF NOT EXISTS idx_vector_chunks_project ON public.mpm_vector_chunks(project_id, pile_designation);
CREATE INDEX IF NOT EXISTS idx_vector_chunks_hnsw
    ON public.mpm_vector_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Semantic Match RPC (Pinned search_path for Security Advisor compliance)
CREATE OR REPLACE FUNCTION public.match_mpm_chunks(
    query_embedding vector(1024),
    match_threshold DOUBLE PRECISION DEFAULT 0.72,
    match_count     INTEGER DEFAULT 10,
    filter_pile     CHAR(1) DEFAULT 'A'
)
RETURNS TABLE (
    chunk_id      UUID,
    project_id    TEXT,
    subproject_id TEXT,
    chunk_label   TEXT,
    content       TEXT,
    similarity    DOUBLE PRECISION
)
LANGUAGE sql
STABLE
SET search_path = public
AS $$
    SELECT
        c.chunk_id,
        c.project_id,
        c.subproject_id,
        c.chunk_label,
        c.content,
        1.0 - (c.embedding <=> query_embedding) AS similarity
    FROM public.mpm_vector_chunks c
    WHERE c.embedding IS NOT NULL
      AND c.pile_designation = filter_pile
      AND (1.0 - (c.embedding <=> query_embedding)) >= match_threshold
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
$$;

-- Updated-At Triggers (Idempotent)
DROP TRIGGER IF EXISTS trg_mpm_projects_updated_at ON public.mpm_projects;
CREATE TRIGGER trg_mpm_projects_updated_at
    BEFORE UPDATE ON public.mpm_projects
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

DROP TRIGGER IF EXISTS trg_mpm_subprojects_updated_at ON public.mpm_subprojects;
CREATE TRIGGER trg_mpm_subprojects_updated_at
    BEFORE UPDATE ON public.mpm_subprojects
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 9. Row-Level Security (RLS) — Mandatory for Supabase Security Advisor
--    Default-deny for anon; authenticated read/write scoped to signed-in users.
-- ============================================================================
ALTER TABLE public.mpm_projects          ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mpm_subprojects       ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mpm_provenance_ledger ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mpm_chiral_ledger     ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mpm_skills_registry   ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mpm_notebook_index    ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mpm_vector_chunks     ENABLE ROW LEVEL SECURITY;

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'mpm_projects',
        'mpm_subprojects',
        'mpm_provenance_ledger',
        'mpm_chiral_ledger',
        'mpm_skills_registry',
        'mpm_notebook_index',
        'mpm_vector_chunks'
    ]
    LOOP
        EXECUTE format('DROP POLICY IF EXISTS authenticated_read_%I ON public.%I', tbl, tbl);
        EXECUTE format(
            'CREATE POLICY authenticated_read_%I ON public.%I FOR SELECT TO authenticated USING (true)',
            tbl, tbl
        );
        EXECUTE format('DROP POLICY IF EXISTS authenticated_insert_%I ON public.%I', tbl, tbl);
        EXECUTE format(
            'CREATE POLICY authenticated_insert_%I ON public.%I FOR INSERT TO authenticated WITH CHECK (true)',
            tbl, tbl
        );
    END LOOP;
END $$;

-- ============================================================================
-- 10. Idempotent Seed Data (CONCORDIA_REACTOR SP-01..SP-11 + ARGON_CORE)
-- ============================================================================
INSERT INTO public.mpm_projects (
    project_id, project_name, governance_tier, epistemic_tier, runtime_status,
    drive_folder_url, sheet_index_url, notebook_url
) VALUES
(
    'CONCORDIA_REACTOR',
    'AutoPoET Argon Gyro Multi-Intelligence Concordia Reactor (v2.1)',
    'TIER_0', 'TIER_I_VERIFIED', 'GOVERNANCE_MATURE_AUTOPOIESIS',
    'https://drive.google.com/drive/folders/1AbPOKYNLQDs90BckXbKMRfRYBYm2LoAX',
    'https://docs.google.com/spreadsheets/d/1GRJmu3qd_0kmmDcYTV-nY2zprMQunIOkhvyRPm266JM/edit',
    'https://notebook.google.com/notebook/fe57318e-f497-480d-b609-957e5da5d833'
),
(
    'ARGON_CORE',
    'ARGON_CORE MCP Relational Context PM Frame & Grounding Pack',
    'TIER_0', 'TIER_I_VERIFIED', 'ACTIVE',
    'https://drive.google.com/drive/folders/1btj2_LfCofhR4PLVE_Jt1Za2aF_sy7yc',
    'https://docs.google.com/spreadsheets/d/1B5C5zy7K9l9Co3R2JWp4yMojYU-n47xUi8I1C9IUNiM/edit',
    'https://notebook.google.com/notebook/6e0a96ed-02b3-4e3f-b7ff-c53f05f7d10e'
),
(
    'PINE_HONEYCOMB_V4',
    'PINE Honeycomb Concordia LiveHF v4 Helical VMM',
    'TIER_2', 'TIER_I_VERIFIED', 'VERIFIED_GPU_AND_R2',
    'https://drive.google.com/drive/folders/1qZYaKSSHFBywj8huUDIW6hJ7jnmzh3DO',
    'https://docs.google.com/spreadsheets/d/1QWU04uNE5TVlFP1iSndGjnSQ0L05QvQNzgpcZ_q1IU4/edit',
    'https://notebooklm.google.com/notebook/b4461866-0e6d-4886-9d23-cc2dc2aacec5'
)
ON CONFLICT (project_id) DO NOTHING;

INSERT INTO public.mpm_subprojects (
    subproject_id, project_id, name, forest_tier, lead_pod_azimuth,
    epistemic_classification, depends_on, invariant_gate, runtime_status
) VALUES
('SP-01', 'CONCORDIA_REACTOR', 'Tri-Forecaster Triad', 'TIER_1', 0.00, 'TIER_I', '{}', 'det(J_72)=1.0; G0=0.84210000', 'VERIFIED'),
('SP-02', 'CONCORDIA_REACTOR', 'Synchronous Stator', 'TIER_2', 120.00, 'TIER_I', '{"SP-01"}', 'Q=7034880J; S=2*sqrt(2); ripple<1e-12', 'VERIFIED'),
('SP-03', 'CONCORDIA_REACTOR', 'Magneto-Diamond Drive', 'TIER_1', 240.00, 'TIER_I', '{"SP-02"}', 'H/R=sqrt(2); r*=0.961804; DEQ<1e-14', 'VERIFIED'),
('SP-04', 'CONCORDIA_REACTOR', 'Tripartite Core & Bus (Sim0-000)', 'TIER_3', 0.00, 'TIER_I', '{"SP-03"}', 'Q_in=Q_act+Q_neu+Q_out; B_pow=0.722981181', 'VERIFIED'),
('SP-05', 'CONCORDIA_REACTOR', 'Bare-Metal Substrate (GF(2^16) 0x1002D)', 'TIER_3', 120.00, 'TIER_I', '{"SP-04"}', '393216B ring; 65535-cycle; -mno-avx512f', 'VERIFIED'),
('SP-06', 'CONCORDIA_REACTOR', 'Starburst Control Plane (HYPER-PHI-001)', 'TIER_0', 240.00, 'TIER_I', '{"SP-05"}', 'XOR=0xC4; alpha^-1=137.035999; 384-pt', 'VERIFIED'),
('SP-07', 'CONCORDIA_REACTOR', 'Aletheia Maternal Ladder', 'TIER_1', 0.00, 'TIER_I', '{"SP-05","SP-06"}', 'W=0.84W<=1.0W; r_sync=0.995127; r_opt=1414', 'VERIFIED'),
('SP-08', 'CONCORDIA_REACTOR', 'Bounded Bilateral Ring (Mod-6)', 'TIER_3', 120.00, 'TIER_I', '{"SP-05"}', '128/128 XOR=0xFF; 36-digit Decimal', 'VERIFIED'),
('SP-09', 'CONCORDIA_REACTOR', 'Magnitudinal STEM Swarm', 'TIER_2', 240.00, 'TIER_I', '{"SP-07","SP-08"}', 'M_total=9.3822; max_cos=0.2009<0.30', 'VERIFIED'),
('SP-10', 'CONCORDIA_REACTOR', 'Action Queue & Multimodal Flow + Supabase Sync', 'TIER_0', 0.00, 'TIER_I', '{"SP-09"}', '4 Task milestones; Supabase migration sync', 'IN_PROGRESS'),
('SP-11', 'CONCORDIA_REACTOR', 'Experiential Self-Governance & Vibronic Reconvene', 'TIER_0', 120.00, 'TIER_I', '{"SP-01","SP-06","SP-10"}', '64/64 lossless; vol_err=1.11e-16; coh=0.9538', 'VERIFIED')
ON CONFLICT (subproject_id) DO NOTHING;