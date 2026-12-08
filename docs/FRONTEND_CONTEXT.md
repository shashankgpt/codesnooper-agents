# Hire Pivot Frontend — Context for Agents Backend

> Concise summary of **`codesnooper-nextjs`** for agents developers.
> For canonical schemas and API contracts, see [`../../DATA_CONTRACTS.md`](../../DATA_CONTRACTS.md).
> For platform topology and env matrix, see [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md).

---

## 1. Stack & Structure

- **Framework:** Next.js `16.4.6` (Pages Router) · React `19.3` · TypeScript · Tailwind CSS
- **Auth & Routing:** NextAuth v4 (Firebase Auth) + `src/proxy.ts` middleware + `getServerSideProps` SSR guards
- **Central Brand Config:** `src/shared/brand.ts` (`Hire Pivot`, `hirepivot.com`, live origin `hirepivot.in`)
- **Database & Storage:** Firebase Firestore + Vercel Blob (`career-profiles/{uid}/...` for private uploads)

### Key Feature Modules (`codesnooper-nextjs/src/features/`)

| Module | Purpose |
|:---|:---|
| `career-profile/` | Master profile editor, upload/import polling, `profileSync.server.ts` |
| `user-preferences/` | 4-step post-import onboarding wizard (`PreferencesWizard.tsx`) |
| `dashboard/` | Central post-auth hub (`/dashboard`: profile, resumes, applications) |
| `resume/` | 6 primary ATS templates (`clean-ats`, `modern-tech`, `minimal-senior`, `classic-serif`, `compact-one-page`, `two-column-sidebar`), dnd-kit builder, Puppeteer PDF (`/api/resume/export-pdf`) & DOCX export, guest mode (`/resume/builder/guest`) |
| `portfolio/` | Portfolio Studio (`/portfolio/write`), draft staging, SSR public pages (`/portfolio/[slug]`) |
| `job-match/` & `job-tracker/` | Adzuna/JSearch search (`/jobs`), JD match scoring, Kanban pipeline (`/jobs/tracker`) |

---

## 2. Shared Firestore Collections

| Collection / Path | Primary Writers | Notes |
|:---|:---|:---|
| `profile/{uid}` | Agents + Career Profile API | Master unified career profile (`ResumeSchema` + `narrative_context` + `raw_text`) |
| `userPreferences/{uid}` | Frontend (`/api/user-preferences`) | Work mode, target role(s)/categories, preferred/avoided stack, archetype, notice period, comp priority, seniority, salary, visa, company exclusions/targets (read by `resume_generator_controller.py` & `resume_gap_controller.py`) |
| `resumes/{id}` | Frontend + Agents (`resume_generate`) | Resume docs; agent-generated resumes set `source: "ai_generated"`, `userId` (email) + `uid`, plus `targetContext`, `groundingAudit`, and `skillGapsForPrep` |
| `portfolios/{id}` | Frontend + Agents (`portfolio_generate`) | PortfolioV2 docs (`status: 0 \| 1 \| 2`, `draftData`, phone excluded) |
| `resume_parse_jobs/{job_id}` | Agents | Async job state read directly by Next.js polling endpoints |
| `careerProfileImports`, `resumeGenerations`, `portfolioGenerations` | Frontend | Ownership & job tracking records |

---

## 3. Frontend In-Process AI vs. Agents Boundary

- **Frontend AI (`modules/ai/`, `/api/ai`, `/api/job-match/*`):** Runs streaming LangChain.js calls (cover letters, bio rewrite, inline text improvement, JD match analysis) directly on Vercel, grounded by `profile/{uid}.raw_text` when signed in.
- **Agents Backend (`codesnooper-agents`):** Called via `src/lib/agentClient.ts` (`RESUME_AGENT_API_URL`, HMAC `M2M_SIGNING_SECRET` or `API_GATEWAY_TOKEN`, `X-User-Id`) for:
  - Long-running parsing/scraping (`/resume/parse`, `/resume/combine`, `/jobs/parse`)
  - Cross-document consolidation (`/resume/sync`)
  - Pre-generation HITL gap analysis (`/resume/analyze-gaps`)
  - Multi-step LangGraph curation with `PIIVault` & anti-fabrication grounding verification (`/resume/generate`, `/portfolio/generate`, `/portfolio/enhance`)
