# Archived: React/Vite frontend scaffold

A partial React + Vite frontend and FastAPI server, started before the plain
HTML/CSS/JS web frontend was designed (`docs/superpowers/specs/2026-09-17-web-frontend-design.md`).
Kept for reference, not used.

Known issues at the time of archiving, which is why it was replaced rather than
extended:

- `server/routes/register.py` called `pipeline.run(source_img=..., reference_img=...)`;
  the real parameters are `source_input` / `reference_input`, so every
  registration request failed with a 500.
- `frontend/src` imports `react-router-dom` and `lucide-react`, which were not
  declared in `package.json`, so a fresh install could not build.
- The server's dependencies were not in `requirements.txt`.

`node_modules/` is not committed; `npm install` in `frontend/` restores it.
