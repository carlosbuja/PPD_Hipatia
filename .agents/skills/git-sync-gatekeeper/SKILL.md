---
name: git-sync-gatekeeper
description: >-
  Controls Multi-PC Git synchronization (PC-Lab <-> PC-Casa) via Sync-In rebase,
  strict Pre-Push auditing against forbidden paths, heavy data, and missing docs,
  and traceable Sync-Out commits. Use at session start and before every commit/push.
---

# Git Sync Gatekeeper (PC-Lab <-> PC-Casa)

## 1. Sync-In Protocol (Start of Session)
1. Check `git status` for an unexpected dirty tree.
2. Fetch and rebase cleanly: `git fetch --all --prune && git pull --rebase`.
3. Read the top handoff banner in `.agents/logs/ai_engineering_log.md`.
4. Remind the team/developer to rebuild local native binaries in `cpp/build/` (`cmake --build cpp/build -j`) since `.so`/build artifacts are gitignored across machines.

## 2. Pre-Push Audit Gate (Blocking Checks)
Reject commit/push immediately if ANY of the following holds:
- Any modification inside `modules/`, `practice/infrastructure/`, `practice/run_practice.py`, or `data/`.
- Any staged or untracked-to-be-added file inside `data/`, `.venv/`, `cpp/build/`, `.oracle_snapshots/`, `practice/outputs/`, or matching `*.so`, `*.o`, `*.a`, `*:Zone.Identifier`.
- Any file larger than **50 MB** in staging (GitHub hard limit is 100 MB; `details.npz` files exceed 600 MB).
- Milestone code changes have not been verified with `numeric-validator-19` (`19/19 checks` + `ASAN`).
- `docs/memoria/B<0-5>_*.md` (including any drastic redesign justification) and `.agents/logs/ai_engineering_log.md` have not been updated by `step-by-step-documenter`.

## 3. Sync-Out Protocol (Clean Commit & Push)
1. Review `git status` and `git diff --cached --stat`.
2. Commit with the traceable format:
   `[B<0-5>][<Componente>] <Resumen conciso> (Checks: <estado>, Model: <LLM>)`
3. Run `git push` and confirm clean tree status.
