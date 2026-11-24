import json
import os
import re
import urllib.parse
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Lead Triage & WhatsApp Follow-Up", layout="wide")
st.title("Lead Triage & 1-Click WhatsApp Follow-Up")
st.caption("Clean messy leads with Python, score priority with AI or rules, and message Hot leads in 1 click.")

# 1. Helper: Clean Indian phone numbers using basic regex
def clean_phone(raw_phone: str) -> str:
    digits = re.sub(r"\D", "", str(raw_phone))
    if len(digits) == 10:
        return "91" + digits
    if len(digits) == 12 and digits.startswith("91"):
        return digits
    return ""  # Invalid or missing number

# 2. Helper: Score lead using OpenAI API if key is provided, else simple keyword fallback
def analyze_lead(name: str, message: str, api_key: str) -> dict:
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            prompt = (
                "Return ONLY valid JSON with keys: priority (Hot/Warm/Cold), "
                "need (short 4-word summary), reply (1 polite 20-word WhatsApp message). "
                f"Lead name: {name}. Inquiry: {message}"
            )
            res = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw_text = res.choices[0].message.content.strip().strip("`json").strip("`")
            return json.loads(raw_text)
        except Exception:
            pass  # Fall back cleanly if API fails or quota runs out

    text = message.lower()
    if any(w in text for w in ["urgent", "today", "ready", "budget", "immediately", "asap"]):
        priority = "Hot"
    elif any(w in text for w in ["price", "quote", "details", "looking", "next month"]):
        priority = "Warm"
    else:
        priority = "Cold"

    reply = f"Hi {name}, thanks for reaching out! Sharing details for your inquiry right away—when is a good time for a quick 5-min call?"
    return {"priority": priority, "need": message[:40] + ("..." if len(message) > 40 else ""), "reply": reply}

# 3. Sidebar: Optional API key (uses Streamlit Secrets or user input)
default_key = st.secrets.get("OPENAI_API_KEY", "") if hasattr(st, "secrets") else ""
api_key = st.sidebar.text_input("OpenAI API Key (optional)", value=default_key, type="password")
st.sidebar.info("Works in Demo Mode even without an API key.")

# 4. Upload CSV or load built-in sample data
uploaded = st.file_uploader("Upload Leads CSV (columns: name, phone, message)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
else:
    df = pd.read_csv("sample_leads.csv")
    st.info("Showing sample leads. Upload your own CSV above anytime.")

# 5. Python Data Cleanup (removes invalid phones and duplicates before AI runs)
df["clean_phone"] = df["phone"].apply(clean_phone)
valid_df = df[df["clean_phone"] != ""].drop_duplicates(subset=["clean_phone"]).copy()
skipped = len(df) - len(valid_df)

# 6. Analyze leads & build 1-click WhatsApp links
results = [analyze_lead(r["name"], str(r["message"]), api_key) for _, r in valid_df.iterrows()]
valid_df["Priority"] = [r.get("priority", "Warm") for r in results]
valid_df["Need"] = [r.get("need", "") for r in results]
valid_df["Draft Reply"] = [r.get("reply", "") for r in results]
valid_df["WhatsApp"] = valid_df.apply(
    lambda r: f"https://wa.me/{r['clean_phone']}?text={urllib.parse.quote(r['Draft Reply'])}",
    axis=1,
)

# 7. Dashboard Metrics & Filter
c1, c2, c3 = st.columns(3)
c1.metric("Valid Unique Leads", len(valid_df))
c2.metric("Hot Leads", int((valid_df["Priority"] == "Hot").sum()))
c3.metric("Duplicates / Invalid Removed", skipped)

filter_choice = st.selectbox("Filter by Priority", ["All", "Hot", "Warm", "Cold"])
view_df = valid_df if filter_choice == "All" else valid_df[valid_df["Priority"] == filter_choice]

st.dataframe(
    view_df[["name", "clean_phone", "Priority", "Need", "Draft Reply", "WhatsApp"]],
    column_config={"WhatsApp": st.column_config.LinkColumn("Message", display_text="Open WhatsApp")},
    use_container_width=True,
    hide_index=True,
)

st.download_button("Download Cleaned Leads CSV", view_df.to_csv(index=False), "cleaned_leads.csv", "text/csv")
