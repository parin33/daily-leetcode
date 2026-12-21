# daily-leetcode

A minimalist, local-first Python coding practice app built with Streamlit and the Gemini API. It generates randomized, self-verified problems focused on Data Science, Machine Learning fundamentals, and core algorithms.

## Features

- **Randomized DS, ML & Algorithms Practice:** Pulls from 15 topics across three focus modes (`Balanced (DS/ML + General)`, `DS & ML Fundamentals`, and `General Coding & Algorithms`), avoiding immediate repeats and recent titles.
- **Self-Verified Problems:** Every generated challenge uses structured Pydantic output and is tested against its own reference solution (2 visible examples + 3 hidden edge cases) before it appears.
- **Readable Matrix & Nested Formatting:** Automatically labels arguments from the function signature and aligns 2D matrices in both Examples and Test Results.
- **Built-in Code Workspace:** Uses `streamlit-code-editor` with Python syntax highlighting, line numbers, VS Code shortcuts, progressive hints, and a reference solution tab.
- **Local Progress Tracking:** Saves generated problems, your latest code drafts, pass status, and daily streaks locally in `history.json` with filter and search controls.
- **Light & Dark Themes:** Switch between Light, Dark, or System mode via the `⋮` menu → **Settings** → **Theme**. Styled with `IBM Plex Sans`, `IBM Plex Mono`, and `Pixelify Sans`.

## Tech Stack

- **UI & Hosting:** Streamlit
- **AI Generation:** `google-genai` (Gemini Interactions API)
- **Validation:** Pydantic
- **Editor:** `streamlit-code-editor`
- **Runtime:** Python 3.14 (standard library only for generated coding problems)

## Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/parin33/daily-leetcode.git
   cd daily-leetcode
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key**
   Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```

5. **Run the app**
   ```bash
   streamlit run app.py
   ```

## Project Structure

```text
daily-leetcode/
├── .streamlit/
│   ├── config.toml            # Light/Dark theme and font configuration
│   └── secrets.toml.example   # API key template (copy to secrets.toml)
├── assets/
│   └── styles.css             # Minimal scoped layout styling
├── app.py                     # Streamlit UI, Gemini generation, history tracking
├── runner.py                  # Subprocess test runner with float tolerance
├── requirements.txt
└── .gitignore
```

## Security Notice (Before Hosting Publicly)

This project is designed to run **locally** (or as a **private** single-user deployment). `runner.py` executes submitted Python code via `exec()` inside a subprocess, which is not a security sandbox. Do **not** deploy this app to a public URL as-is:

- Replace local `exec()` execution with an isolated sandbox or LLM-based grading.
- Switch to per-user API keys (BYOK) or add rate limiting so visitors cannot exhaust your quota.
- Replace the shared `history.json` file with per-session or database-backed storage.

## Disclaimer

This is a personal learning project shared as-is with no guarantees or warranties. Feel free to browse, learn from it, or run it locally at your own risk (especially since `runner.py` executes Python code directly via `exec()`). Bring your own Gemini API key.