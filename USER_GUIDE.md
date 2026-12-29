# SkillGap Learning and Career Pathway Assistant

## User guide

This guide explains how to start the local app and use its document Q&A, career skill comparison, and source monitoring features.

## 1. Start the app

The app uses Ollama models on this computer. Start Ollama first, then open PowerShell in the project folder:

```powershell
cd C:\Users\anush\OneDrive\Desktop\miniproject
ollama list
```

The app expects `gemma3:1b` for answers and `embeddinggemma` for document search. If either model is missing, download it with:

```powershell
ollama pull gemma3:1b
ollama pull embeddinggemma
```

Start the app on port 8503:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8503
```

Open <http://127.0.0.1:8503> in a browser. If the port is already in use, change `8503` in the command and the browser address to another available port, such as `8504`.

## 2. Create an account or sign in

The first time, choose **Create account**, enter a username and password, and submit the form. Later, use **Sign in** with that account. Account records are stored locally under the current Windows user account. The first account created on this computer is assigned the administrator role; later accounts are student accounts.

This is a local student prototype. Its sign-in is not a production authentication service. Keep control of the Windows account and its local SkillGap data because the first local app account receives administrator access.

## 3. Add documents and rebuild the search index

Administrators can use the sidebar to manage documents already in the project's `docs` folder. To add `.txt` or text-based `.pdf` files:

1. Choose the file or files in the sidebar.
2. Select **Upload**.
3. Select **Save uploads and rebuild index**.

To reprocess the files already in `docs`, select **Rebuild from docs folder**. Wait for the success message before asking questions. The app builds a replacement search index and switches to it after the build succeeds.

Scanned PDFs that contain only page images may not provide searchable text.

## 4. Ask questions about documents

Open **Document Q&A**, enter a question, and submit it. Answers use the indexed documents and display the source file names when available. Use the **Search scope** menu in the sidebar to limit results to learning resources or Data Analyst sources.

If answers do not reflect recently added documents, rebuild the index and try again.

## 5. Compare skills with a career role

Open **Career Skill Gap**:

1. Choose a starter career role, or use a custom role if that option is available.
2. Optionally upload a job description. Review and edit the required, preferred, and other skill lists that the app finds.
3. Optionally upload a resume. Review and edit the detected student skills. You can also enter skills yourself.
4. Optionally set proficiency levels for skills.
5. Select **Compare skills**.
6. Review matched skills, gaps, proficiency notes, learning suggestions, and the source files.
7. Select **Download skill-gap report** to save the comparison and its sources as a Markdown file.

Job descriptions and resumes are used for the current comparison and are not saved to the project documents or search index. Starter role lists are simplified checklists; review them against the actual job posting. Proficiency ratings are self-reported and are not validated by an exam.

## 6. Save or remove a student profile

Expand **Save or delete your student profile** on the Career Skill Gap tab. Saving requires checking the consent box. The app saves the target role, skill lists, and proficiency ratings locally; it does not save uploaded resumes or job descriptions. Use **Delete saved profile** to remove the saved profile.

## 7. Submit feedback

After a comparison, use **Feedback and corrections** to rate the result, choose the skill or issue, and optionally add a short correction note. Feedback is stored locally and does not automatically change the role skill lists.

## 8. View Source Monitor

Administrators can open **Admin: Source Monitor** to see source metadata and freshness, the indexed chunk count, the latest ingestion result, recent ingestion attempts, and saved feedback. Student accounts do not see this tab or the document-management controls. The history panel shows up to 10 recent attempts; the latest status is shown as an initial entry when no history file exists yet.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| The page does not open | Check that the Streamlit command is still running and use the same port in the browser address. |
| The app says Ollama is not responding | Start the Ollama app and check `ollama list` in PowerShell. Confirm `gemma3:1b` and `embeddinggemma` are installed. |
| A comparison has no skills | Add skills in **Your skills** or upload a resume with selectable text, then review the detected list. |
| New documents do not appear in answers | Use **Rebuild from docs folder** and wait for the success message. |
| The report download button is missing | Run **Compare skills** first; the button appears below a completed comparison. |

## Current prototype limits

- App accounts and data are local to this computer; authentication is not designed for production deployment.
- Administrator access is a local prototype role stored in the local account database; it is not a production authorization service.
- Role requirements and extracted resume/job skills need human review.
- No formal accuracy or performance evaluation has been completed against a labeled test set.
- Local model response time depends on the computer's memory and processor/GPU.
