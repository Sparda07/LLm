# FootballMind on Vercel

This folder is a small static page for Vercel (for example `footballmind.vercel.app`). It shows the app full screen.
The app itself runs on a Hugging Face Space, because Vercel cannot run a Streamlit server.

```
visitor ──▶ footballmind.vercel.app (this folder) ──iframe──▶ <user>-footballmind.hf.space (Streamlit app)
```

## Publishing

1. **Deploy the app to Hugging Face** with `python scripts/13_deploy_space.py`. The script's docstring has the
   one-time setup: `pip install huggingface_hub`, `hf auth login` and `GROQ_API_KEY`. The script writes the app
   address into `web/config.js`.
2. **Deploy this folder to Vercel.** Pick one:
   - **From the command line:** `cd web`, then `npx vercel --prod`. The first run asks you to log in and to name
     the project. The name `footballmind` gives `footballmind.vercel.app` if it is free.
   - **From the dashboard:** vercel.com → Add New → Project → import the GitHub repo. Set Root Directory to
     `web` and Framework Preset to "Other". Every push to `main` then redeploys the page.
3. **Keep the Space awake (optional).** In the GitHub repo, go to Settings → Secrets and variables → Actions →
   Variables and add `FOOTBALLMIND_APP_URL` with the app address. The workflow
   `.github/workflows/keep-awake.yml` then opens the app every 6 hours. A free Space otherwise sleeps after a
   few days with no visitors.

## What visitors get

- **Their own chats.** Each browser gets a random id, stored in `localStorage` and passed as `?v=`. Visitors do
  not see each other's chats. Chats reset when the Space restarts.
- **A rationed Groq key**, shared by everyone. The defaults are 120 LLM-written answers per hour, 800 per day and
  20 per visit. You can change them with the Space variables `FOOTBALLMIND_LLM_PER_HOUR`,
  `FOOTBALLMIND_LLM_PER_DAY` and `FOOTBALLMIND_LLM_PER_SESSION`. Over a limit, the answer comes from the template.
  The evidence and numbers are the same; only the wording is plainer.
