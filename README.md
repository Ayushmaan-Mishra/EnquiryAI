# EnquiryAI — Intelligent Customer Enquiry Automation

A compact AI & Automation internship assignment for a training and certification company. The company receives hundreds of enquiries a day; manually classifying them, requesting missing details and drafting responses creates repetitive work. EnquiryAI turns a batch of enquiries into structured, reviewable customer-service drafts.

## Workflow

1. **Ingest** enquiries from manual lines or UTF-8 CSV (`enquiry` column).
2. **Categorise** customer intent with a single Gemini batch request.
3. **Extract and validate** explicit evidence and identify missing information against category-specific requirements.
4. **Generate a personalised response** from the AI's structured response plan using controlled wording. Apply transparent priority and next-action rules.
5. **Present results** in a table and individual detail views; download a CSV. Human review is required, and nothing is sent automatically.

```mermaid
flowchart TD
    A[Manual input or CSV] --> B[Validate and assign enquiry IDs]
    B --> C[Gemini via LangChain: single structured batch]
    C --> D[Pydantic validation and evidence checks]
    D --> E[Missing fields, safe response and priority rules]
    E --> F[Streamlit results and session state]
    F --> G[CSV export and human review]
```

## Stack

Python 3.12, Streamlit, LangChain, ChatGoogleGenerativeAI, Gemini (`gemini-3.5-flash-lite` by default), Pydantic, Pandas and python-dotenv. No database, external messaging, multiple agents or deployment required.

## Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` locally and provide your Google AI Studio API key. Never commit the key or paste it into an enquiry.

```dotenv
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_engine
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open <http://localhost:8501>. Choose **Load Sample Enquiries**, then **Analyse Enquiries**. The API is not called by loading samples, downloading results or opening detail views. Re-analysing the identical successful batch reuses session results. CSV and manual inputs are combined, with a maximum of 50 enquiries per batch and 2,000 characters each.

## Interview samples

| Enquiry | Expected category | Expected priority |
|---|---|---|
| A company wants training but hasn't mentioned the number of employees or type of training. | Corporate Training | Medium |
| Please share the fees. | Pricing Enquiry | Medium |
| An individual wants to know which certification to pursue. | Certification Guidance | Normal |
| A bank wants training for 1,500 employees. | Enterprise Training | High |
| A college wants cybersecurity training for 200 students. | Institutional Training | High |

The original inputs are available in [sample_enquiries.csv](sample_enquiries.csv). The categories and priorities shown above are the expected outcomes; the live demonstration batch produced the same five categories and priorities. Its unmodified CSV export is available in [results/enquiryai_results.csv](results/enquiryai_results.csv).

## Demonstration Video

[Watch the EnquiryAI demonstration (MP4)](demo/EnquiryAI_Demonstration.mp4)

The 81-second Full HD video captures the working Streamlit application: manual and CSV input options, loading the five interview scenarios, a successful live Gemini batch, summary metrics, structured results, expanded pricing and enterprise-training enquiries, and CSV export. The waiting time is shortened in editing; the displayed results are genuine.

## Output structure

| Column | Meaning |
|---|---|
| Enquiry ID | Stable identifier within the batch |
| Original Enquiry | Customer-provided text |
| Category | Intent classification |
| Customer Type | Individual, company, bank, educational institution, other organisation or not specified |
| Available Information | Explicit quoted evidence from the enquiry |
| Missing Information | Category-specific details needed before follow-up |
| Suggested Response | Safe, personalised draft; not sent |
| Priority | High, Medium or Normal |
| Recommended Next Action | Internal review and follow-up advice |

## Accuracy and safety

- One structured model invocation per new batch. Pydantic rejects malformed output, and ID mapping rejects missing, extra or duplicate records.
- Evidence must match literal customer text; numeric group counts must be whole tokens followed by a participant noun. Missing fields are derived locally and cannot be removed merely by a model's question ordering.
- System instructions treat enquiries as untrusted data. The final response is assembled from approved phrases, category, verified numeric group size and missing-field questions rather than arbitrary free-form LLM text. This prevents fabricated fee amounts, offers, certification names, links and company promises from entering drafts.
- **High:** explicitly stated group of 100+ participants in an organisational/training enquiry, requiring human follow-up. **Medium:** other training or pricing enquiries. **Normal:** certification guidance and general enquiries. Educational training remains institutional even when large. The threshold is a proposed business rule, not supplied company policy.
- Credentials are read from `.env` or environment variables; no secrets are logged by the app. CSV export escapes possible spreadsheet formulas. No emails or messages are automatically sent.

## Limitations

- Official pricing, certification catalogue, availability, policies and training schedules were not provided; the tool asks for clarification or routes to a human rather than asserting these facts.
- The LLM's classification and semantic evidence selection can still be wrong, especially with ambiguous, multilingual or adversarial text. Literal matching checks provenance, not semantic correctness. Numeric counts written in words or unusual formats may require manual review. Controlled wording limits expressive flexibility but avoids unsupported claims.
- Results live only in the browser session; this is a lightweight prototype. Gemini requires a valid key, available model, network access, and quota. Customer text is sent to Gemini on analysis; use appropriate consent and avoid sensitive data.
- Offline unit tests use mocked structured responses. The included demonstration and results CSV capture a separate successful live five-scenario batch; reproducing it requires a configured key and working network.

## Verification status

- All 14 offline engine tests passed on 29 December 2026.
- Streamlit, LangChain, the Google GenAI integration, Pydantic, Pandas and python-dotenv were installed in the local Python 3.12 environment.
- A live Gemini batch successfully processed all five scenarios on 29 December 2026: five categories, five enquiries requiring clarification and two high priorities.
- The actual downloaded CSV contains five records and all nine output columns.
- The demonstration MP4 was verified as H.264, 1920 × 1080, 30 fps and 81.47 seconds, with successful full-file decoding.
- Confidential configuration, virtual environments, caches and intermediate recording assets are excluded from the submission.

## Project files

- `app.py` — Streamlit interface
- `engine.py` — input validation, structured AI analysis, evidence checking, draft generation and CSV export
- `test_engine.py` — offline tests
- `requirements.txt` and `.env.example` — local setup and configuration template
- `sample_enquiries.csv` — original five interview scenarios
- `results/enquiryai_results.csv` — genuine demonstration batch export
- `demo/EnquiryAI_Demonstration.mp4` — final demonstration video
