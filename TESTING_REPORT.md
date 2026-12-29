# SkillGap Learning and Career Pathway Assistant

## Testing report

**Run date:** 2026-12-29  
**Test environment:** Windows, local Streamlit app at `127.0.0.1:8503`, local Ollama models `gemma3:1b` and `embeddinggemma`  
**Test type:** Manual smoke checks and Python syntax checks. This is not a formal accuracy, security, or performance evaluation.

## Summary

The app started and accepted a local sign-in. The document index rebuilt successfully from the 12 project sources, and a sample Data Analyst skill comparison returned matches, gaps, and a cited learning resource. The report-download button appeared under the comparison. Several flows remain untested and are listed below.

## Test results

| ID | Area | Check performed | Result |
| --- | --- | --- | --- |
| T-01 | Python syntax | Parsed `app.py`, `answer_pipeline.py`, and `ingestion_pipeline.py` with Python's AST parser. | **Pass** — all three files parsed without syntax errors. |
| T-02 | App and sign-in | Opened the local app at `127.0.0.1:8503` and observed the signed-in local account. | **Pass** — the signed-in app view loaded. |
| T-03 | Index rebuild | Used **Rebuild from docs folder** in the running app. | **Pass** — app reported that 12 documents were rebuilt; Source Monitor showed 12 source files, 25 document pages, and 40 indexed chunks. |
| T-04 | Required skill comparison | Compared a Data Analyst role with sample student skills: SQL, Excel, Python, and Dashboarding. | **Pass** — SQL, Excel, and Dashboarding were listed as matches; missing required and preferred skills were listed as gaps. |
| T-05 | Learning recommendation and citation | Reviewed the sample comparison's resource recommendation. | **Pass** — a learning resource from `docs\\powerbi_analyst_path.txt` and its Microsoft Learn link appeared with the recommendation. |
| T-06 | Report download control | Checked the completed comparison screen. | **Partial** — **Download skill-gap report** appeared. The downloaded Markdown file was not opened or checked. |
| T-07 | Source Monitor | Checked source count, chunk count, and latest ingestion result. | **Pass** — the monitor showed the successful rebuild and its counts. Recent-history persistence after a new run has not yet been confirmed. |
| T-08 | Document Q&A | Asked a new question through the Q&A tab during this test session. | **Not run** — the Q&A flow was not reached during this check. |
| T-09 | Profile and feedback | Saved/deleted a profile and submitted feedback. | **Not run** — these actions were not part of this smoke check. |
| T-10 | User document upload | Uploaded a new TXT/PDF file and rebuilt from the upload flow. | **Not run** — the rebuild check used the existing `docs` folder. |
| T-11 | Administrator access | Added local role migration and guarded Source Monitor and document-management controls. | **Code change complete; manual role checks pending.** Confirm an administrator sees these controls and a student account does not. |

## Notes and limitations

- An earlier rebuild attempt failed on Windows because the running app held the existing Chroma database open. The pipeline was changed to build a separate index folder and switch to it after verification; the later in-app rebuild succeeded. Failure handling has not been exhaustively tested.
- The sample comparison used an edited skill list, not a real resume or job description. It confirms one basic comparison path only.
- The report button's presence was checked, but its downloaded file contents and encoding were not verified.
- Local response speed and retrieval accuracy were not measured against a labeled benchmark.
- The local sign-in and administrator role are prototypes; they have not been security-tested.
- Role checklists and detected skills need human review. The app does not independently certify a student's proficiency.

## Recommended follow-up checks

1. Ask a question with a known answer in an indexed document and confirm the answer cites the right source.
2. Download and open a skill-gap report to verify its contents and filename.
3. Save and delete a student profile; confirm that the changes persist after signing out and back in.
4. Submit feedback and confirm it appears in Source Monitor.
5. Upload a small TXT and a selectable-text PDF, rebuild, then confirm both are searchable.
6. Test a controlled failure, such as stopping Ollama before a comparison, and confirm the app shows a useful error without losing the existing index.
7. Create or use a student account and verify it cannot see source-monitor data or document-management controls; verify the first account retains admin access.
8. Run a documented set of representative roles, resumes, and job descriptions to measure comparison accuracy and retrieval quality.
