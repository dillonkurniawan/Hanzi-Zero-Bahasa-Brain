-- Durable learner-history tables for BahasaBrain on Vercel.
-- Run this once in Supabase: SQL Editor -> New query -> Run.

create extension if not exists pgcrypto;

create table if not exists public.user_attempts (
    id uuid primary key default gen_random_uuid(),
    user_id text not null check (user_id ~ '^user00[1-9]$|^user010$'),
    word_id bigint not null,
    is_correct boolean not null,
    response_time_sec double precision not null default 0
        check (response_time_sec >= 0 and response_time_sec <= 86400),
    quiz_type text not null default 'web',
    attempted_at timestamptz not null default now()
);

create index if not exists user_attempts_user_time_idx
    on public.user_attempts (user_id, attempted_at);
create index if not exists user_attempts_word_idx
    on public.user_attempts (user_id, word_id);

create table if not exists public.question_attempts (
    id uuid primary key default gen_random_uuid(),
    user_id text not null check (user_id ~ '^user00[1-9]$|^user010$'),
    question_id text not null,
    selected_answer text not null check (selected_answer in ('A', 'B', 'C', 'D')),
    is_correct boolean not null,
    response_time_sec double precision not null default 0
        check (response_time_sec >= 0 and response_time_sec <= 86400),
    attempted_at timestamptz not null default now()
);

create index if not exists question_attempts_user_time_idx
    on public.question_attempts (user_id, attempted_at);

alter table public.user_attempts enable row level security;
alter table public.question_attempts enable row level security;

-- API keys still need PostgreSQL table privileges. Keep browser roles locked
-- out and grant the server-side service role only the operations the app uses.
revoke all on table public.user_attempts from anon, authenticated;
revoke all on table public.question_attempts from anon, authenticated;

grant usage on schema public to service_role;
grant select, insert on table public.user_attempts to service_role;
grant select, insert on table public.question_attempts to service_role;

-- No browser/anonymous policies are created. Only the server-side secret or
-- legacy service-role key can read or write these tables.
