from io import StringIO
import json
import os
import re
import urllib.parse
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Lead Triage & WhatsApp Follow-Up", layout="wide")
st.title("Lead Triage & 1-Click WhatsApp Follow-Up")
st.caption("Separates broken/duplicate rows from usable leads, scores priority with AI or rules, and messages Hot leads in 1 click.")

FALLBACK_SAMPLE_CSV = """name,phone,message
Ananya Chatterjee,+91 98301 44210,Urgent requirement for 3BHK flat near New Town ready to move
Rohit Sharma,9831099887,Looking for 2BHK budget details and site visit this weekend
Ananya Chatterjee,9830144210,Duplicate entry with same phone number
Priya Nair,9830,Too short phone number to test validation
Debashis Bose,,Missing phone number asking for brochure
Meera Kapoor,09874561230,Wants price quote and callback after 6 PM
Arjun Mehta,abc9830011223,Letters inside phone field - looking for office space
Ritika Ghosh,9836543210,
"""

COLUMN_ALIASES = {
    "name": ["name", "full_name", "fullname", "lead_name", "customer_name"],
    "phone": ["phone", "phone_number", "mobile", "mobile_number", "contact", "whatsapp"],
    "message": ["message", "notes", "note", "inquiry", "enquiry", "requirement", "query"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    rename_map = {}
    for target, aliases in COLUMN_ALIASES.items():
        if target not in df.columns:
            for alias in aliases:
                if alias in df.columns:
                    rename_map[alias] = target
                    break
    return df.rename(columns=rename_map)


# 1. Helper: Validate & clean Indian mobile numbers with exact reason
def inspect_phone(raw_phone) -> tuple[str, str]:
    """Returns (clean_91_number_or_empty, reason_if_broken)."""
    if raw_phone is None or pd.isna(raw_phone) or str(raw_phone).strip() == "":
        return "", "Missing phone number"

    raw_str = str(raw_phone).strip()
    if re.search(r"[a-zA-Z]", raw_str):
        return "", f"Invalid characters in phone ({raw_str})"

    digits = re.sub(r"\D", "", raw_str)
    if len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    elif len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]

    if len(digits) != 10:
        return "", f"Invalid digit count ({len(digits)} digits; needs 10)"

    if digits[0] not in {"6", "7", "8", "9"}:
        return "", f"Invalid Indian mobile prefix ({digits[0]}xx)"

    return "91" + digits, ""


# 2. Helper: Score lead using OpenAI API if key is provided, else simple keyword fallback
def analyze_lead(name: str, message: str, api_key: str) -> dict:
    clean_msg = " ".join(str(message).split())

    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            prompt = (
                "Return ONLY valid JSON with keys: priority (Hot/Warm/Cold), "
                "need (full concise summary of the lead's requirement without cutting off words), "
                "reply (1 polite 20-word WhatsApp message). "
                f"Lead name: {name}. Full inquiry: {clean_msg}"
            )
            res = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw_text = res.choices[0].message.content.strip().strip("`json").strip("`")
            parsed = json.loads(raw_text)
            if not parsed.get("need"):
                parsed["need"] = clean_msg
            return parsed
        except Exception:
            pass  # Fall back cleanly if API fails or quota runs out

    text = clean_msg.lower()
    if any(w in text for w in ["urgent", "today", "ready", "budget", "immediately", "asap"]):
        priority = "Hot"
    elif any(w in text for w in ["price", "quote", "details", "looking", "next month"]):
        priority = "Warm"
    else:
        priority = "Cold"

    reply = f"Hi {name}, thanks for reaching out! Sharing details for your inquiry right away—when is a good time for a quick 5-min call?"
    return {"priority": priority, "need": clean_msg, "reply": reply}


# 3. Sidebar: Optional API key (uses Streamlit Secrets or user input)
default_key = st.secrets.get("OPENAI_API_KEY", "") if hasattr(st, "secrets") else ""
api_key = st.sidebar.text_input("OpenAI API Key (optional)", value=default_key, type="password")
st.sidebar.info("Works in Demo Mode even without an API key.")

# 4. Upload CSV or load built-in sample data
uploaded = st.file_uploader("Upload Leads CSV (columns: name, phone, message)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
elif os.path.exists("sample_leads.csv"):
    df = pd.read_csv("sample_leads.csv")
    st.info("Showing sample_leads.csv. Upload your own CSV above anytime.")
else:
    df = pd.read_csv(StringIO(FALLBACK_SAMPLE_CSV))
    st.info("Showing built-in sample leads. Upload your own CSV above anytime.")

df = normalize_columns(df)
missing_cols = [c for c in ["name", "phone"] if c not in df.columns]
if missing_cols:
    st.error(f"Missing required column(s): {', '.join(missing_cols)}. Found: {list(df.columns)}")
    st.stop()

if "message" not in df.columns:
    df["message"] = ""

# 5. Separate Broken Data vs. Complete & Valid Leads
valid_records = []
broken_records = []
seen_phones = set()

for idx, row in df.iterrows():
    name = "" if pd.isna(row.get("name")) else str(row.get("name")).strip()
    message = "" if pd.isna(row.get("message")) else str(row.get("message")).strip()
    clean_num, phone_issue = inspect_phone(row.get("phone"))

    issues = []
    if not name:
        issues.append("Missing name")
    if phone_issue:
        issues.append(phone_issue)
    elif clean_num in seen_phones:
        issues.append(f"Duplicate phone ({clean_num})")
    if not message:
        issues.append("Missing message/inquiry")

    if issues:
        broken_records.append({
            "row": idx + 2,
            "name": name or "(blank)",
            "raw_phone": "" if pd.isna(row.get("phone")) else str(row.get("phone")).strip(),
            "message": message or "(blank)",
            "issue_reason": " | ".join(issues),
        })
    else:
        seen_phones.add(clean_num)
        valid_records.append({
            "name": name,
            "clean_phone": clean_num,
            "message": message,
        })

valid_df = pd.DataFrame(valid_records)
broken_df = pd.DataFrame(broken_records)

# 6. Analyze complete valid leads & build 1-click WhatsApp links
if not valid_df.empty:
    results = [analyze_lead(r["name"], str(r["message"]), api_key) for _, r in valid_df.iterrows()]
    valid_df["Priority"] = [r.get("priority", "Warm") for r in results]
    valid_df["Need"] = [r.get("need", "") for r in results]
    valid_df["Draft Reply"] = [r.get("reply", "") for r in results]
    valid_df["WhatsApp"] = valid_df.apply(
        lambda r: f"https://wa.me/{r['clean_phone']}?text={urllib.parse.quote(r['Draft Reply'])}",
        axis=1,
    )

# 7. Dashboard Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Rows", len(df))
c2.metric("Ready Leads", len(valid_df))
c3.metric("Hot Leads", int((valid_df["Priority"] == "Hot").sum()) if not valid_df.empty else 0)
c4.metric("Broken / Skipped", len(broken_df))

tab_ready, tab_broken = st.tabs([
    f"Ready Leads ({len(valid_df)})",
    f"Broken Data & Issues ({len(broken_df)})",
])

with tab_ready:
    if valid_df.empty:
        st.warning("No complete, valid leads found in this file.")
    else:
        filter_choice = st.selectbox("Filter by Priority", ["All", "Hot", "Warm", "Cold"])
        view_df = valid_df if filter_choice == "All" else valid_df[valid_df["Priority"] == filter_choice]

        st.dataframe(
            view_df[["name", "clean_phone", "Priority", "Need", "Draft Reply", "WhatsApp"]],
            column_config={"WhatsApp": st.column_config.LinkColumn("Message", display_text="Open WhatsApp")},
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download Ready Leads CSV",
            view_df.to_csv(index=False),
            "cleaned_leads.csv",
            "text/csv",
        )

with tab_broken:
    if broken_df.empty:
        st.success("No broken or duplicate rows found.")
    else:
        st.warning("These rows were held back from outreach because they have missing fields, invalid/duplicate numbers, or no message.")
        st.dataframe(broken_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Broken Data Report CSV",
            broken_df.to_csv(index=False),
            "broken_leads.csv",
            "text/csv",
        )
