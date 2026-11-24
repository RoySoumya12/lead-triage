# Lead Triage & 1-Click WhatsApp Follow-Up

A lightweight Python + Streamlit tool that cleans raw customer inquiry CSVs, prioritizes leads (Hot / Warm / Cold), and generates 1-click WhatsApp follow-up links.

## How It Works
1. **Python & Regex Cleanup:** Standardizes 10-digit Indian phone numbers, drops invalid numbers, and removes duplicate leads using `pandas` before making any API calls.
2. **AI / Rule Scoring:** Categorizes leads as `Hot`, `Warm`, or `Cold` and drafts a short reply (uses OpenAI `gpt-4o-mini` if an API key is provided, with a built-in fallback for demo mode).
3. **1-Click Action:** Generates pre-filled `wa.me` WhatsApp links and exports a cleaned CSV.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free (Streamlit Community Cloud)
1. Upload `app.py`, `requirements.txt`, and `sample_leads.csv` to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repo, and click **Deploy**.
3. (Optional) Add `OPENAI_API_KEY = "sk-..."` under **App Settings → Secrets**.
