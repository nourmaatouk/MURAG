import os
import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import ast
from io import StringIO

import fitz  # PyMuPDF
import pdfplumber
import pandas as pd
from tqdm import tqdm

# Optional: Gemini
try:
    import google.generativeai as genai
except Exception:
    genai = None


def configure_gemini(api_key: Optional[str] = None):
    if not api_key:
        api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Google API key not set. Please set the GOOGLE_API_KEY environment variable.")
    if genai is None:
        raise RuntimeError("google-generativeai is not installed but GOOGLE_API_KEY provided")
    genai.configure(api_key=api_key)
    # Use a vision-capable fast model
    return genai.GenerativeModel("gemini-2.0-flash-exp")


VISION_PROMPT = """
You are a data analyst specialized in public-company annual reports. From this single page (consider both text and visuals if available), extract structured business data suitable for pattern recognition and time-series analysis.

Return ONLY a valid Python dictionary (no prose). Follow this schema and rules strictly:

schema_version: "1.0"
document:
  company: string | null
  ticker: string | null
  exchange: string | null
  report_type: string | null  # e.g., "Annual Report", "Integrated Report"
  fiscal_year: int | null
  page: int | null
time_periods: [ { label: string, start: "YYYY-MM-DD"|null, end: "YYYY-MM-DD"|null } ]
financials:
  revenue: { value: float|null, currency: "EUR"|"USD"|"GBP"|null, unit: "B"|"M"|"K"|null, yoy: float|null, source: string|null }
  gross_margin_pct: float|null
  operating_margin_pct: float|null
  ebit: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  ebitda: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  net_income: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  eps: { value: float|null, unit: "currency_per_share"|null, yoy: float|null }
  free_cash_flow: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  capex: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  order_intake: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  backlog: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
segments: [ { name: string, metric: "revenue"|"profit"|"employees"|string, value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null, share_of_total_pct: float|null } ]
geographies: [ { region: string, metric: string, value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null } ]
products: [ { name: string, metric: string, value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null } ]
workforce:
  employees_total: int|null
  women_pct: float|null
  training_hours_per_employee: float|null
  attrition_pct: float|null
  regions: [ { region: string, employees: int|null } ]
ai_initiatives:
  projects: [ { name: string, summary: string } ]
  partnerships: [ { partner: string, scope: string } ]
  models_llms: [ "GPT-4", "Gemini", "Claude" ]
  platforms: [ "Vertex AI", "Azure OpenAI" ]
  investments: { amount: float|null, currency: string|null, unit: "B"|"M"|"K"|null, notes: string|null }
esg:
  scope1_tco2e: float|null
  scope2_tco2e: float|null
  renewable_energy_pct: float|null
  water_m3: float|null
  waste_tons: float|null
  safety_trir: float|null
  material_topics: [ string ]
clients_and_cases: [ { client: string|null, sector: string|null, case_summary: string, value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, outcomes: string|null } ]
guidance_and_outlook:
  guidance_items: [ { metric: string, value: string|float|null, period: string|null } ]
  risks: [ string ]
  opportunities: [ string ]
events:
  mna: [ { type: "acquisition"|"divestiture"|"JV", target: string, value: float|null, currency: string|null, unit: "B"|"M"|"K"|null } ]
  leadership_changes: [ { role: string, person: string, action: "appointed"|"departed" } ]
patterns:
  growth_trends: [ string ]
  margin_trends: [ string ]
  geography_trends: [ string ]
  product_trends: [ string ]
  risk_patterns: [ string ]
  ai_adoption_patterns: [ string ]
text_signals:
  claims: [ string ]
  superlatives: [ string ]
  modality_markers: [ string ]
confidence:
  overall: float|null
  fields: { key_path: float }
raw:
  page_text: string
  tables: [ { headers: [string]|null, rows: [ [string] ] } ]

Rules:
- Normalize numbers: parse %, K/M/B; store numeric values as floats. Use currency codes (EUR/USD/GBP) when known.
- Map synonyms to canonical keys (e.g., "turnover" -> revenue, "operating margin" -> operating_margin_pct).
- If multiple years appear, prefer the page’s headline fiscal year; include others in arrays or note briefly in patterns.
- Use null for missing fields; never invent values.
- Keep strings concise; ground all claims in this page.
- Return only the Python dict literal as the entire output.

Here’s the page text:
"""


def pil_image_from_pix(pix: "fitz.Pixmap"):
    from PIL import Image
    if pix.n - pix.alpha >= 4:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    mode = "RGBA" if pix.alpha else "RGB"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    return img


def ocr_page_with_gemini(model, img, page_text: str) -> Dict[str, Any]:
    def _safe_parse_dict(txt: str) -> Dict[str, Any]:
        # Try to extract a code/JSON block
        s = txt
        # Prefer content between first '{' and last '}'
        start = s.find('{')
        end = s.rfind('}')
        if start != -1 and end != -1 and end > start:
            s = s[start:end+1]
        # Try JSON first
        try:
            return json.loads(s)
        except Exception:
            pass
        # Try Python literal (single quotes etc.)
        try:
            return ast.literal_eval(s)
        except Exception:
            return {}

    try:
        parts = [VISION_PROMPT, f"{page_text}", img]
        resp = model.generate_content(parts)
        text = resp.text or "{}"
        parsed = _safe_parse_dict(text)
        return {"biz_data": parsed}
    except Exception as e:
        return {"error": str(e), "biz_data": {}}


def extract_native(pdf_path: Path):
    pages = []
    tables_all = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pnum, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            pages.append({"page": pnum, "text": text})
            try:
                tables = page.extract_tables() or []
                for t_idx, table in enumerate(tables, start=1):
                    tables_all.append({
                        "page": pnum,
                        "table_index": t_idx,
                        "headers": table[0] if table and any(table[0]) else None,
                        "rows": table[1:] if table and len(table) > 1 else table,
                    })
            except Exception:
                pass
    return pages, tables_all


def extract_images_with_pymupdf(pdf_path: Path):
    doc = fitz.open(str(pdf_path))
    images = []
    for pnum in range(len(doc)):
        page = doc[pnum]
        pix = page.get_pixmap(dpi=200, alpha=False)
        images.append({"page": pnum + 1, "pix": pix})
    return images


def unify_to_rows(
    pages_native: List[Dict[str, Any]],
    tables_native: List[Dict[str, Any]],
    vision_results: Dict[int, Dict[str, Any]],
    doc_name: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # 1) Page text as one row per page
    for p in pages_native:
        rows.append({
            "type": "page_text",
            "file": doc_name,
            "page": p["page"],
            "section": "text",
            "key": "page_text",
            "value": p.get("text", ""),
            "source": "native",
        })

    # 2) Native tables: one row per cell
    for t in tables_native:
        headers = t.get("headers")
        rows_list = t.get("rows") or []
        for r_idx, row in enumerate(rows_list, start=1):
            for c_idx, cell in enumerate(row or [], start=1):
                key = None
                if headers and c_idx <= len(headers):
                    key = headers[c_idx - 1]
                rows.append({
                    "type": "table_cell",
                    "file": doc_name,
                    "page": t["page"],
                    "section": f"table_{t['table_index']}",
                    "row": r_idx,
                    "col": c_idx,
                    "key": (key or f"col_{c_idx}"),
                    "value": (cell or "").strip() if isinstance(cell, str) else ("" if cell is None else str(cell)),
                    "source": "native",
                })

    # 3) Vision results: business data + optional legacy fields
    def flatten(prefix: str, obj: Any) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                new_prefix = f"{prefix}.{k}" if prefix else str(k)
                items.extend(flatten(new_prefix, v))
        elif isinstance(obj, list):
            for i, v in enumerate(obj, start=1):
                items.extend(flatten(f"{prefix}[{i}]", v))
        else:
            items.append({"key": prefix, "value": "" if obj is None else str(obj)})
        return items

    for page_num, vr in vision_results.items():
        # New business data section
        biz = vr.get("biz_data") or {}
        for kv in flatten("business", biz):
            rows.append({
                "type": "biz_field",
                "file": doc_name,
                "page": page_num,
                "section": "vision_biz",
                "key": kv["key"],
                "value": kv["value"],
                "source": "gemini",
            })
        # Legacy optional fields if present (keep CSV behavior)
        if vr.get("page_summary"):
            rows.append({
                "type": "page_summary",
                "file": doc_name,
                "page": page_num,
                "section": "vision",
                "key": "summary",
                "value": vr["page_summary"],
                "source": "gemini",
            })
        for kv in vr.get("key_values", []) or []:
            rows.append({
                "type": "key_value",
                "file": doc_name,
                "page": page_num,
                "section": "vision",
                "key": str(kv.get("key", "")),
                "value": str(kv.get("value", "")),
                "source": "gemini",
            })
        for t_idx, table in enumerate(vr.get("tables", []) or [], start=1):
            headers = table.get("headers")
            for r_idx, row in enumerate(table.get("rows", []) or [], start=1):
                for c_idx, cell in enumerate(row or [], start=1):
                    key = None
                    if headers and c_idx <= len(headers):
                        key = headers[c_idx - 1]
                    rows.append({
                        "type": "table_cell",
                        "file": doc_name,
                        "page": page_num,
                        "section": f"vision_table_{t_idx}",
                        "row": r_idx,
                        "col": c_idx,
                        "key": (key or f"col_{c_idx}"),
                        "value": str(cell) if cell is not None else "",
                        "source": "gemini",
                    })
    return rows


def write_unified_csv(rows: List[Dict[str, Any]], out_csv: Path):
    expected_cols = ["type", "file", "page", "section", "row", "col", "key", "value", "source"]
    if not rows:
        pd.DataFrame(columns=expected_cols).to_csv(out_csv, index=False, encoding="utf-8-sig")
        return
    df = pd.DataFrame(rows)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None
    df.sort_values(["file", "page", "section", "row"], na_position="last", inplace=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")


def write_features_csv(feature_rows: List[Dict[str, Any]], out_csv: Path):
    if not feature_rows:
        pd.DataFrame(columns=DETAILED_COLUMNS).to_csv(out_csv, index=False, encoding="utf-8-sig")
        return
    df = pd.DataFrame(feature_rows)
    for c in DETAILED_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df[DETAILED_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")


def _nested_get(d: Dict[str, Any], path: List[str], default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, None)
        if cur is None:
            return default
    return cur


def select_features_row(file_name: str, page: int, biz: Dict[str, Any]) -> Dict[str, Any]:
    doc = biz.get("document", {}) or {}
    fin = biz.get("financials", {}) or {}
    wrk = biz.get("workforce", {}) or {}
    ai = biz.get("ai_initiatives", {}) or {}
    esg = biz.get("esg", {}) or {}
    patt = biz.get("patterns", {}) or {}
    clients = biz.get("clients_and_cases", []) or []

    def safe(v):
        return None if v in ("", "null", "None") else v

    row = {
        "file": file_name,
        "page": page,
        "company": safe(doc.get("company")),
        "ticker": safe(doc.get("ticker")),
        "fiscal_year": safe(doc.get("fiscal_year")),
        # Financials
        "revenue_value": safe(_nested_get(fin, ["revenue", "value"])),
        "revenue_currency": safe(_nested_get(fin, ["revenue", "currency"])),
        "revenue_unit": safe(_nested_get(fin, ["revenue", "unit"])),
        "revenue_yoy": safe(_nested_get(fin, ["revenue", "yoy"])),
        "operating_margin_pct": safe(fin.get("operating_margin_pct")),
        "free_cash_flow_value": safe(_nested_get(fin, ["free_cash_flow", "value"])),
        "free_cash_flow_currency": safe(_nested_get(fin, ["free_cash_flow", "currency"])),
        "free_cash_flow_unit": safe(_nested_get(fin, ["free_cash_flow", "unit"])),
        "eps_value": safe(_nested_get(fin, ["eps", "value"])),
        # Workforce
        "employees_total": safe(wrk.get("employees_total")),
        "women_pct": safe(wrk.get("women_pct")),
        "training_hours_per_employee": safe(wrk.get("training_hours_per_employee")),
        # AI initiatives
        "ai_projects_count": len(ai.get("projects", []) or []),
        "ai_partnerships": ", ".join([p.get("partner", "") for p in (ai.get("partnerships", []) or []) if p.get("partner")]) or None,
        "models_llms": ", ".join(ai.get("models_llms", []) or []) or None,
        # ESG
        "renewable_energy_pct": safe(esg.get("renewable_energy_pct")),
        "scope1_tco2e": safe(esg.get("scope1_tco2e")),
        "scope2_tco2e": safe(esg.get("scope2_tco2e")),
        # Clients / cases
        "notable_clients_count": len(clients),
        "notable_clients": ", ".join([c.get("client") for c in clients if c.get("client")][:5]) or None,
        # Patterns
        "growth_trends": "; ".join(patt.get("growth_trends", []) or []) or None,
        "margin_trends": "; ".join(patt.get("margin_trends", []) or []) or None,
    }
    return row


def extract_full_text(pdf_path: Path) -> Tuple[str, int]:
    texts: List[str] = []
    page_count = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_count += 1
            t = (page.extract_text() or "").strip()
            if t:
                texts.append(t)
    full_text = "\n\n".join(texts)
    return full_text, page_count


DOC_CSV_PROMPT = """
You are an expert in business report analysis.
I will provide you with the full text of a report (it may be an annual report, strategic report, market analysis, etc.).
Your task is to extract only the following general features from the report and present them in a CSV file with columns exactly as listed below:

Columns:

Report_Title

Publication_Date

Author_or_Organization

Number_of_Pages

Revenue

Profit_or_Loss

Operating_Margin

Cash_Flow

Earnings_Per_Share

Dividends

Key_Business_Sectors

Geographic_Distribution

Number_of_Employees

Number_of_Clients_or_Projects

Main_Products_or_Services

Key_Achievements

Major_Investments_or_Acquisitions

Partnerships

Innovation_and_RnD

Technology_Adoption

Target_Markets

Emerging_Technologies

Competitive_Positioning

Environmental_Initiatives

Social_Impact_Metrics

Governance_Structure

Market_Risks

Operational_Risks

Regulatory_Risks

Strategic_Priorities

Growth_Targets

Planned_Innovations

Instructions:

If a value is not mentioned in the report, leave it blank in the CSV.

Do not add extra columns or commentary.

Ensure all fields are in plain text without line breaks.

Output only the CSV content, without explanations.
"""

CSV_COLUMNS = [
    "Report_Title",
    "Publication_Date",
    "Author_or_Organization",
    "Number_of_Pages",
    "Revenue",
    "Profit_or_Loss",
    "Operating_Margin",
    "Cash_Flow",
    "Earnings_Per_Share",
    "Dividends",
    "Key_Business_Sectors",
    "Geographic_Distribution",
    "Number_of_Employees",
    "Number_of_Clients_or_Projects",
    "Main_Products_or_Services",
    "Key_Achievements",
    "Major_Investments_or_Acquisitions",
    "Partnerships",
    "Innovation_and_RnD",
    "Technology_Adoption",
    "Target_Markets",
    "Emerging_Technologies",
    "Competitive_Positioning",
    "Environmental_Initiatives",
    "Social_Impact_Metrics",
    "Governance_Structure",
    "Market_Risks",
    "Operational_Risks",
    "Regulatory_Risks",
    "Strategic_Priorities",
    "Growth_Targets",
    "Planned_Innovations",
]


def analyze_report_with_gemini_to_features(model, full_text: str) -> Dict[str, Any]:
    try:
        resp = model.generate_content([DOC_CSV_PROMPT, full_text])
        csv_text = (resp.text or "").strip()
        # Parse CSV
        reader = csv.DictReader(StringIO(csv_text))
        rows = list(reader)
        row = rows[0] if rows else {}
        # Normalize/sanitize and keep only expected columns
        out: Dict[str, Any] = {}
        for col in CSV_COLUMNS:
            v = row.get(col, "")
            if isinstance(v, str):
                v = v.replace("\r", " ").replace("\n", " ").strip()
            out[col] = v
        return out
    except Exception as e:
        return {col: "" for col in CSV_COLUMNS}


# Detailed, wide-schema prompt for document-level extraction
DETAILED_PROMPT = """
You are an expert financial and business analyst. Extract, summarize, and structure all key information from the report (you will receive full text and a few KPI page images) in a clear, organized format.

Required sections and how to map them into the schema below:
- Executive Summary: brief bullets capturing key highlights, top financials, and strategic focus -> put concise bullets into highlights.key_achievements and fill financials and strategy fields accordingly.
- Financial Performance: revenue, operating margin, cash flow, dividends, EPS, and YoY trends -> populate the financials object with numeric values (value, currency, unit, yoy where applicable).
- Business & Innovation: major projects, AI/tech advancements, acquisitions, partnerships -> use highlights.innovation_and_rnd, highlights.technology_adoption, highlights.major_investments_or_acquisitions, highlights.partnerships; also fill company.main_products_or_services and company.key_business_sectors.
- ESG & Sustainability: climate goals, diversity stats, social impact -> use highlights.environmental_initiatives and highlights.social_impact_metrics; add governance notes to highlights.governance_structure when relevant.
- Leadership & Governance: board changes/composition, executive compensation, governance practices -> add concise bullets under highlights.governance_structure.
- Client & Market Impact: case studies, testimonials, industry positioning -> use highlights.competitive_positioning; also fill company.clients_or_projects, company.key_business_sectors, and strategy.target_markets.
- Future Outlook: 2025+ priorities, growth strategies, risks -> populate strategy.* and risks.* lists and related metrics.

Return ONLY a valid Python dictionary (no prose), matching this schema. Use null for missing values.
Normalize numbers and include exact figures where available: handle French/European formats (e.g., 22 096,3 -> 22096.3; 13,3% -> 13.3). Map French synonyms: "Chiffre d’affaires" -> revenue.value, "Marge opérationnelle" -> operating_margin_pct, "Free cash flow organique" -> cash_flow.value, "Résultat normalisé par action" -> eps.value, "Dividende" -> dividends.value.
Express YoY trends explicitly when possible (e.g., Revenue YoY: -1.9).

schema_version: "2.0"
document:
  title: string|null
  publication_date: string|null
  author_or_org: string|null
  pages: int|null
financials:
  revenue: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null, yoy: float|null }
  profit_or_loss: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null }
  operating_margin_pct: float|null
  cash_flow: { value: float|null, currency: string|null, unit: "B"|"M"|"K"|null }
  eps: { value: float|null }
  dividends: { value: float|null, currency: string|null }
company:
  employees_total: int|null
  clients_or_projects: int|null
  key_business_sectors: [string]
  geographic_distribution: [string]
  main_products_or_services: [string]
highlights:
  key_achievements: [string]
  major_investments_or_acquisitions: [string]
  partnerships: [string]
  innovation_and_rnd: [string]
  technology_adoption: [string]
  target_markets: [string]
  emerging_technologies: [string]
  competitive_positioning: [string]
  environmental_initiatives: [string]
  social_impact_metrics: [string]
  governance_structure: [string]
risks:
  market_risks: [string]
  operational_risks: [string]
  regulatory_risks: [string]
strategy:
  strategic_priorities: [string]
  growth_targets: [string]
  planned_innovations: [string]

Rules:
- Derive values from both text and any provided images if present.
- Use currency codes (EUR, USD, GBP) when available; infer from symbols (€, $) if clear.
- Use short bullet-like strings for list fields; keep language professional and concise.
- Prefer the latest fiscal year on this report.
- Do not fabricate; use null for unknowns.
- Return only the Python dict literal.
"""

# Columns for the detailed unified CSV (one row per PDF)
DETAILED_COLUMNS = [
    "Report_Title",
    "Publication_Date",
    "Author_or_Organization",
    "Number_of_Pages",
    # Financials
    "Revenue_Value",
    "Revenue_Currency",
    "Revenue_Unit",
    "Revenue_YoY",
    "Profit_or_Loss_Value",
    "Profit_or_Loss_Currency",
    "Profit_or_Loss_Unit",
    "Operating_Margin_Pct",
    "Cash_Flow_Value",
    "Cash_Flow_Currency",
    "Cash_Flow_Unit",
    "Earnings_Per_Share",
    "Dividends_Value",
    "Dividends_Currency",
    # Company
    "Number_of_Employees",
    "Number_of_Clients_or_Projects",
    "Key_Business_Sectors",
    "Geographic_Distribution",
    "Main_Products_or_Services",
    # Highlights
    "Key_Achievements",
    "Major_Investments_or_Acquisitions",
    "Partnerships",
    "Innovation_and_RnD",
    "Technology_Adoption",
    "Target_Markets",
    "Emerging_Technologies",
    "Competitive_Positioning",
    "Environmental_Initiatives",
    "Social_Impact_Metrics",
    "Governance_Structure",
    # Risks
    "Market_Risks",
    "Operational_Risks",
    "Regulatory_Risks",
    # Strategy
    "Strategic_Priorities",
    "Growth_Targets",
    "Planned_Innovations",
]

# --- MURAG prompts for describing images and tables ---
MURAG_IMAGE_PROMPT = """
You are an expert analyst using the MURAG style to describe visuals in business reports.
Task: Given a page image and the page text, produce a concise, structured description of the visual content (charts, infographics, photos, KPIs).

Return ONLY a valid Python dict with this schema (no prose outside the dict):
{
  "page": int|null,
  "type": "image",
  "title": str|null,
  "summary": [str],
  "key_metrics": [ { "label": str, "value": float|str|null, "unit": str|null, "pct": float|null, "yoy": float|null } ],
  "entities": [str],
  "insights": [str],
  "risks": [str],
  "opportunities": [str],
  "confidence": float|null
}

Guidelines:
- Use bullet-like short strings for lists (summary, insights, risks, opportunities).
- Normalize numbers (handle European formats: 22 096,3 -> 22096.3; 13,3% -> 13.3).
- Map French terms to English labels when obvious (e.g., "Chiffre d’affaires" -> "Revenue").
- Include exact figures where readable; do not fabricate.
"""

MURAG_TABLE_PROMPT = """
You are an expert analyst using the MURAG style to summarize tables in business reports.
Task: Given the page text context and a table in Markdown format, produce a concise, structured description of the table.

Return ONLY a valid Python dict with this schema (no prose outside the dict):
{
  "page": int|null,
  "type": "table",
  "title": str|null,
  "summary": [str],
  "key_metrics": [ { "label": str, "value": float|str|null, "unit": str|null, "pct": float|null, "yoy": float|null } ],
  "entities": [str],
  "insights": [str],
  "risks": [str],
  "opportunities": [str],
  "confidence": float|null
}

Guidelines:
- Use bullet-like short strings.
- Normalize numbers; map common French financial terms to English labels.
- Prefer explicit values found in the table.
- Leave null when unknown.
"""


def _safe_parse_py_or_json(txt: str) -> Dict[str, Any]:
    s = txt or ""
    a = s.find('{'); b = s.rfind('}')
    if a != -1 and b != -1 and b > a:
        s = s[a:b+1]
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return {}


def table_to_markdown(headers: Optional[List[str]], rows: Optional[List[List[str]]]) -> str:
    headers = headers or []
    rows = rows or []
    if not headers and not rows:
        return ""
    # Ensure all cells are strings
    def s(x):
        if x is None:
            return ""
        return x if isinstance(x, str) else str(x)
    out = []
    if headers:
        out.append("| " + " | ".join([s(h) for h in headers]) + " |")
        out.append("| " + " | ".join(["---" for _ in headers]) + " |")
    for r in rows:
        out.append("| " + " | ".join([s(c) for c in r]) + " |")
    return "\n".join(out)


def murag_describe_image(model, img, page_text: str, page_num: int) -> Dict[str, Any]:
    try:
        parts = [MURAG_IMAGE_PROMPT, f"Page number: {page_num}", "Page text:", page_text or "", img]
        resp = model.generate_content(parts)
        return _safe_parse_py_or_json(resp.text or "")
    except Exception as e:
        return {"type": "image", "page": page_num, "summary": [f"error: {e}"]}


def murag_describe_table(model, page_text: str, page_num: int, table_md: str, table_index: int) -> Dict[str, Any]:
    try:
        parts = [
            MURAG_TABLE_PROMPT,
            f"Page number: {page_num}",
            "Page text:", page_text or "",
            "Table (Markdown):",
            table_md or "",
        ]
        resp = model.generate_content(parts)
        d = _safe_parse_py_or_json(resp.text or "")
        if "type" not in d:
            d["type"] = "table"
        if "page" not in d:
            d["page"] = page_num
        if not d.get("title"):
            d["title"] = f"Table {table_index}"
        return d
    except Exception as e:
        return {"type": "table", "page": page_num, "title": f"Table {table_index}", "summary": [f"error: {e}"]}


def process_pdf_to_murag_unified(pdf_path: Path, use_gemini: bool = True) -> List[Dict[str, Any]]:
    # Native extraction
    pages_native, tables_native = extract_native(pdf_path)

    # Prepare vision model
    model = None
    if use_gemini:
        model = configure_gemini()

    # Page images
    page_images = []
    try:
        doc = fitz.open(str(pdf_path))
        for pnum in range(len(doc)):
            try:
                pix = doc[pnum].get_pixmap(dpi=200, alpha=False)
                page_images.append(pil_image_from_pix(pix))
            except Exception:
                page_images.append(None)
    except Exception:
        page_images = [None] * len(pages_native)

    vision_results: Dict[int, Dict[str, Any]] = {}

    if model is not None:
        # Describe each page image
        for p in pages_native:
            pnum = p["page"]
            img = page_images[pnum - 1] if 0 <= (pnum - 1) < len(page_images) else None
            if img is not None:
                murag_img = murag_describe_image(model, img, p.get("text", ""), pnum)
            else:
                murag_img = {"type": "image", "page": pnum, "summary": ["no image rendered"]}
            vision_results.setdefault(pnum, {"biz_data": {}})
            vision_results[pnum]["biz_data"].setdefault("murag", {})
            vision_results[pnum]["biz_data"]["murag"]["image"] = murag_img

        # Describe each native table
        for t in tables_native:
            page_num = t.get("page")
            headers = t.get("headers")
            rows = t.get("rows")
            md = table_to_markdown(headers, rows)
            page_text = next((pg.get("text", "") for pg in pages_native if pg["page"] == page_num), "")
            desc = murag_describe_table(model, page_text, page_num, md, t.get("table_index", 0))
            vision_results.setdefault(page_num, {"biz_data": {}})
            vision_results[page_num]["biz_data"].setdefault("murag", {})
            vision_results[page_num]["biz_data"]["murag"].setdefault("tables", []).append(desc)

    # Build unified rows combining native + MURAG (stored under biz_data.murag.*)
    doc_name = pdf_path.name
    rows = unify_to_rows(pages_native, tables_native, vision_results, doc_name)
    return rows


def _detect_currency_from_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    if "€" in s or " eur" in s.lower():
        return "EUR"
    if "$" in s or " usd" in s.lower():
        return "USD"
    if "£" in s or " gbp" in s.lower():
        return "GBP"
    return ""


def aggregate_features_from_unified_rows(all_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_rows:
        by_file.setdefault(r.get("file") or "", []).append(r)

    features: List[Dict[str, Any]] = []

    for file_name, rows in by_file.items():
        # Initialize feature row
        feat: Dict[str, Any] = {c: "" for c in DETAILED_COLUMNS}
        feat["Report_Title"] = Path(file_name).stem
        try:
            feat["Number_of_Pages"] = max([int(r.get("page") or 0) for r in rows])
        except Exception:
            feat["Number_of_Pages"] = ""

        # Collect MURAG metrics
        metrics: List[Dict[str, Any]] = []
        summaries: List[str] = []
        partnerships: List[str] = []

        # Temporary holders
        revenue = {"value": None, "unit": "", "yoy": None, "currency": ""}
        op_margin = None
        cash_flow = {"value": None, "unit": "", "currency": ""}
        eps = None
        dividend = {"value": None, "currency": ""}
        employees = None

        for r in rows:
            if r.get("type") == "biz_field" and isinstance(r.get("key"), str):
                k = r["key"]
                v = r.get("value")
                # capture summary items
                if ".murag.image.summary[" in k or ".murag.tables[" in k and ".summary[" in k:
                    if isinstance(v, str) and v.strip():
                        summaries.append(v.strip())
                # capture entities (useful for partnerships/clients)
                if ".murag" in k and ".entities[" in k and isinstance(v, str) and v.strip():
                    partnerships.append(v.strip())
                # capture key_metrics fields
                if ".murag" in k and ".key_metrics[" in k and (k.endswith(".label") or k.endswith(".value") or k.endswith(".unit") or k.endswith(".pct") or k.endswith(".yoy")):
                    # Identify metric index and field
                    try:
                        idx_s = k.split("key_metrics[")[1].split("]")[0]
                        idx = max(int(idx_s) - 1, 0)
                    except Exception:
                        idx = 0
                    field = k.split("].")[-1]
                    while len(metrics) <= idx:
                        metrics.append({})
                    if field in ("label", "value", "unit", "pct", "yoy"):
                        metrics[idx][field] = v

        # Heuristic mapping from labels to features
        def norm(s):
            return (s or "").lower()

        for m in metrics:
            lbl = norm(m.get("label"))
            if not lbl:
                continue
            unit = m.get("unit") or ""
            cur = _detect_currency_from_text(m.get("label") or "")
            if not cur:
                cur = _detect_currency_from_text(unit)
            # revenue
            if any(w in lbl for w in ["revenue", "sales", "turnover", "chiffre", "c.a", "chiffre d’affaires", "chiffre d'affaires"]):
                if revenue["value"] is None:
                    revenue["value"] = m.get("value")
                    revenue["unit"] = unit
                    revenue["yoy"] = m.get("yoy")
                    revenue["currency"] = cur
            # operating margin
            if "operating" in lbl and "margin" in lbl or "marge" in lbl:
                if op_margin is None:
                    op_margin = m.get("pct") if m.get("pct") not in (None, "") else m.get("value")
            # cash flow
            if "cash flow" in lbl or "flux de trésorerie" in lbl or "fcf" in lbl:
                if cash_flow["value"] is None:
                    cash_flow["value"] = m.get("value")
                    cash_flow["unit"] = unit
                    cash_flow["currency"] = cur
            # eps
            if "eps" in lbl or ("résultat" in lbl and "action" in lbl):
                if eps is None:
                    eps = m.get("value")
            # dividend
            if "dividend" in lbl or "dividende" in lbl:
                if dividend["value"] is None:
                    dividend["value"] = m.get("value")
                    dividend["currency"] = cur
            # employees
            if "employee" in lbl or "salari" in lbl or "collaborateur" in lbl:
                if employees is None:
                    employees = m.get("value")

        # Fill features row
        if revenue["value"] is not None:
            feat["Revenue_Value"] = revenue["value"]
            feat["Revenue_Unit"] = revenue["unit"]
            feat["Revenue_YoY"] = revenue["yoy"] if revenue["yoy"] not in (None, "") else ""
            feat["Revenue_Currency"] = revenue["currency"]
        if op_margin is not None:
            feat["Operating_Margin_Pct"] = op_margin
        if cash_flow["value"] is not None:
            feat["Cash_Flow_Value"] = cash_flow["value"]
            feat["Cash_Flow_Unit"] = cash_flow["unit"]
            feat["Cash_Flow_Currency"] = cash_flow["currency"]
        if eps is not None:
            feat["Earnings_Per_Share"] = eps
        if dividend["value"] is not None:
            feat["Dividends_Value"] = dividend["value"]
            feat["Dividends_Currency"] = dividend["currency"]
        if employees is not None:
            feat["Number_of_Employees"] = employees

        # Put a few top summary bullets as Key_Achievements
        if summaries:
            feat["Key_Achievements"] = "; ".join(summaries[:5])
        # Basic partnerships list from entities
        if partnerships:
            feat["Partnerships"] = "; ".join(sorted(set(partnerships))[:10])

        features.append(feat)

    return features


def write_features_txt(feature_rows: List[Dict[str, Any]], out_txt: Path):
    lines = []
    for feat in feature_rows:
        lines.append(f"Report: {feat.get('Report_Title', '')}")
        lines.append(f"Pages: {feat.get('Number_of_Pages', '')}")
        if feat.get('Revenue_Value'):
            lines.append(f"Revenue: {feat.get('Revenue_Value', '')} {feat.get('Revenue_Unit', '')} {feat.get('Revenue_Currency', '')} (YoY: {feat.get('Revenue_YoY', '')})")
        if feat.get('Operating_Margin_Pct'):
            lines.append(f"Operating Margin: {feat.get('Operating_Margin_Pct', '')}")
        if feat.get('Cash_Flow_Value'):
            lines.append(f"Cash Flow: {feat.get('Cash_Flow_Value', '')} {feat.get('Cash_Flow_Unit', '')} {feat.get('Cash_Flow_Currency', '')}")
        if feat.get('Earnings_Per_Share'):
            lines.append(f"EPS: {feat.get('Earnings_Per_Share', '')}")
        if feat.get('Dividends_Value'):
            lines.append(f"Dividends: {feat.get('Dividends_Value', '')} {feat.get('Dividends_Currency', '')}")
        if feat.get('Number_of_Employees'):
            lines.append(f"Employees: {feat.get('Number_of_Employees', '')}")
        if feat.get('Key_Achievements'):
            lines.append(f"Key Achievements: {feat.get('Key_Achievements', '')}")
        if feat.get('Partnerships'):
            lines.append(f"Partnerships: {feat.get('Partnerships', '')}")
        lines.append("")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def write_full_murag_txt(all_rows: List[Dict[str, Any]], out_txt: Path):
    # Group by file
    from collections import defaultdict
    by_file = defaultdict(list)
    for r in all_rows:
        by_file[r.get("file") or ""].append(r)
    lines = []
    for file_name, rows in by_file.items():
        lines.append(f"==== {file_name} ====")
        for r in rows:
            t = r.get("type")
            page = r.get("page")
            if t == "page_text":
                lines.append(f"[Page {page}] TEXT:\n{r.get('value','').strip()}\n")
            elif t == "table_cell":
                # Only print table headers once per table
                continue  # skip cell-level output for brevity
            elif t == "biz_field":
                k = r.get("key")
                v = r.get("value")
                # Show only MURAG summaries and key_metrics
                if ".murag.image.summary[" in k or ".murag.tables[" in k and ".summary[" in k:
                    lines.append(f"[Page {page}] MURAG Summary: {v}")
                if ".murag.image.key_metrics[" in k or ".murag.tables[" in k and ".key_metrics[" in k:
                    lines.append(f"[Page {page}] MURAG Metric: {k.split('.')[-2]}: {v}")
            # Optionally, add more details if needed
        lines.append("")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Extract all information from PDFs (text, tables, images) into a readable text summary using MURAG for image and table descriptions")
    parser.add_argument("-o", "--out", type=Path, default=Path("out/full_murag.txt"), help="Output TXT path")
    parser.add_argument("--recursive", action="store_true", help="Search 'pdfs' subfolders recursively")
    parser.add_argument("--no-gemini", action="store_true", help="Disable Gemini for vision/LLM steps")
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    pdf_dir = base_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(pdf_dir.rglob("*.pdf") if args.recursive else pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found. Place files into '{pdf_dir}' and run again.")
        return

    all_rows: List[Dict[str, Any]] = []
    for pdf in tqdm(pdfs, desc="Processing PDFs (MURAG)", unit="file"):
        try:
            rows = process_pdf_to_murag_unified(pdf, use_gemini=not args.no_gemini)
        except Exception:
            rows = []
        all_rows.extend(rows)

    write_full_murag_txt(all_rows, args.out)

if __name__ == "__main__":
    main()
