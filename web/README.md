# FootballMind on Vercel

This folder is a small static page for Vercel. It shows the app full screen. The app itself runs on
Streamlit Community Cloud (free), because Vercel cannot run a Streamlit server. Hugging Face Docker Spaces
would also work, but they now need a PRO subscription; `scripts/13_deploy_space.py` still supports them.

```
visitor ──▶ <project>.vercel.app (this folder) ──iframe──▶ footballmind.streamlit.app (Streamlit app, `demo` branch)
```

## Publishing

1. **Push the app branch.** Run `python scripts/14_publish_demo_branch.py`. This pushes the `demo` branch: code,
   derived case table and models, and no keys.
2. **Create the app (one time).** Go to share.streamlit.io, sign in with GitHub, then Create app → Deploy a public
   app from GitHub, and fill in:
   - Repository: `Sparda07/LLm`
   - Branch: `demo`
   - Main file path: `app.py`
   - App URL: `footballmind`
   - Advanced settings → Python version: 3.11
   - Advanced settings → Secrets:
     ```toml
     GROQ_API_KEY = "gsk_..."
     FOOTBALLMIND_PUBLIC = "1"
     ```
   After this, re-running step 1 updates the live app automatically.
3. **Point this page at the app.** `config.js` holds the app address. If you picked a different App URL in step 2,
   change the address in `config.js`.
4. **Deploy this folder.** Run `npx vercel --prod` from `web/`.
5. **Keep the app awake (optional).** In the GitHub repo, go to Settings → Secrets and variables → Actions →
   Variables and add `FOOTBALLMIND_APP_URL` = `https://footballmind.streamlit.app`. The workflow
   `.github/workflows/keep-awake.yml` then visits the app every 6 hours.

## What visitors get

- **Their own chats.** Each browser gets a random id, stored in `localStorage` and passed as `?v=`. Visitors do not
  see each other's chats. Chats reset when the app restarts.
- **A rationed Groq key**, shared by everyone. The defaults are 120 LLM-written answers per hour, 800 per day and
  20 per visit. Change them with the secrets `FOOTBALLMIND_LLM_PER_HOUR`, `FOOTBALLMIND_LLM_PER_DAY` and
  `FOOTBALLMIND_LLM_PER_SESSION`. Over a limit, the answer comes from the template: same evidence and numbers,
  plainer wording.
