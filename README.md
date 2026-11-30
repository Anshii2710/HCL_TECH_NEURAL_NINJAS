# Annual Report Intelligence & Comparison Platform

An AI-powered platform to analyze, compare, and retrieve information from the annual reports of three NSE-listed IT companies.

The application uses document processing, structured data extraction, Retrieval-Augmented Generation (RAG), hybrid search, and Large Language Models (LLMs) to answer questions and compare companies using evidence extracted exclusively from official annual reports.

Users can upload annual reports, explore financial and operational comparisons through interactive dashboards, and ask natural-language questions with page-level citations.

---

## 1. Problem Statement

Annual reports contain extensive information about a company's financial performance, workforce, business segments, geographical presence, investments, risks, and future strategies.

However, these reports are often 200–400 pages long, making manual comparison time-consuming and difficult.

Our solution aims to:

- Process annual reports from three NSE-listed IT companies.
- Extract and organize information from large PDF documents.
- Normalize financial metrics and units for meaningful comparisons.
- Generate comparison tables and interactive charts.
- Answer natural-language questions using report-based evidence.
- Provide company, report, fiscal year, and page-level citations.
- Refuse questions when sufficient evidence is unavailable.

**Core principle: Every factual answer and comparison must be traceable to the original annual reports.**

## 2. Project Objectives

The application focuses on two primary requirements.

### R1: Company Comparison Dashboard

Extract and compare financial and operational metrics from the annual reports of three companies.

Potential comparison metrics:

- Revenue from operations
- Operating profit and operating margins
- Employee headcount
- Employee attrition
- Geographical revenue distribution
- Business segment revenue
- AI investments and strategic initiatives

The extracted information will be cleaned, normalized, and stored in a structured database.

The comparison engine will generate comparison tables and interactive Plotly charts.

Every numerical value must retain its original report and page reference.

### R2: Question Answering System

Develop a RAG-based question-answering system that:

1. Accepts natural-language questions.
2. Retrieves relevant information from uploaded annual reports.
3. Generates answers grounded exclusively in retrieved evidence.
4. Provides citations for factual claims.
5. Returns an explicit "Not found in the provided annual reports" response when evidence is insufficient.

---

## 3. Overall System Architecture

The application consists of four major layers:

1. **Frontend Layer:** Streamlit interface for PDF uploads, questions, answers, and visualizations.
2. **Document Processing Layer:** PDF extraction, table extraction, cleaning, normalization, chunking, and metadata management.
3. **Comparison and Retrieval Layer:** Structured financial data processing, embeddings, ChromaDB, BM25, RRF, and Cross-Encoder.
4. **Answering and Presentation Layer:** LLM generation, evidence validation, citation generation, comparison tables, and interactive charts.

### High-Level Architecture

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[Upload 3 Annual Reports]

    B --> C[PDF Validation]
    C --> D[Document Processing]

    D --> E[Text Extraction - PyMuPDF]
    D --> F[Table Extraction - pdfplumber]

    E --> G[Cleaning and Chunking]
    F --> H[Cleaning and Normalization]

    G --> I[QA Pipeline]
    H --> J[Structured Data Storage - SQLite]

    I --> K[MiniLM Embeddings]
    K --> L[ChromaDB]

    I --> M[BM25 Index]

    N[User Question] --> O[Query Processing]
    O --> P[Semantic Search]
    O --> Q[Keyword Search]

    L --> P
    M --> Q

    P --> R[RRF]
    Q --> R

    R --> S[Cross-Encoder]
    S --> T[Evidence Validation]
    T --> U[LLM Answer Generation]
    U --> V[Citation Validation]
    V --> W[Final Answer]

    J --> X[Python Comparison Engine]
    X --> Y[Comparison Tables]
    X --> Z[Plotly Charts]

    Y --> AA[Streamlit Dashboard]
    Z --> AA
    W --> AA
```

---

## 4. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | Streamlit | Interactive application |
| Programming language | Python | Backend implementation |
| PDF text extraction | PyMuPDF | Extract text and page information |
| Table extraction | pdfplumber | Extract structured tables |
| Text processing | Python, Regex | Clean and normalize text |
| Chunking | Custom Python | Divide documents into meaningful chunks |
| Structured storage | SQLite | Store normalized financial metrics |
| Embedding model | all-MiniLM-L6-v2 | Generate document and query embeddings |
| Vector database | ChromaDB | Store embeddings and metadata |
| Keyword retrieval | BM25 | Exact keyword-based retrieval |
| Rank fusion | RRF | Combine semantic and keyword rankings |
| Re-ranking | Cross-Encoder | Improve relevance of retrieved passages |
| LLM | Gemini Flash / GPT-OSS | Generate evidence-grounded answers |
| Validation | Python, Pydantic | Validate outputs and citations |
| Visualization | Plotly | Interactive comparison charts |
| Version control | Git and GitHub | Collaboration and source management |

---

# PART A: DOCUMENT INGESTION

## 5. PDF Upload and Validation

Users will upload three annual reports through the Streamlit file uploader.

The PDFs will not be committed to the GitHub repository.

### Validation Layer

Before processing, validate:

- File format is PDF.
- The documents are readable and preferably machine-readable, not scanned.
- Each report belongs to the intended company.
- Fiscal years match or any mismatch is explicitly recorded.
- Documents are valid annual reports rather than unrelated files.
- Required files are not duplicated.

If reports are scanned, OCR may be required. The initial implementation prioritizes machine-readable PDFs.

## 6. PDF Extraction

Two extraction approaches will be used.

### A. Text Extraction – PyMuPDF

PyMuPDF extracts text page by page.

Preserve:

- Company name
- Report name
- Fiscal year
- PDF page number
- Extracted text

### B. Table Extraction – pdfplumber

Annual reports contain important numerical information in tables.

pdfplumber will be used to extract structured tables, including:

- Revenue figures
- Profit and loss statements
- Employee statistics
- Segment-wise revenue
- Geographical revenue distribution

Table extraction should retain the original table structure and source page.

---

# PART B: COMPARISON DASHBOARD (R1)

## 7. Cleaning and Processing

Extracted information is cleaned before being used for comparisons.

Processing includes:

- Removing unnecessary whitespace and formatting noise.
- Cleaning extracted table values.
- Handling missing and inconsistent values.
- Identifying metric names and reporting periods.
- Preserving source page references.
- Standardizing financial and numerical formats.

## 8. Normalization of Values and Units

Financial figures from different reports may use different units.

For example:

- INR
- INR million
- INR crore
- INR billion

The normalization layer converts comparable values into a consistent representation.

Example:

| Original value | Normalized value |
|---|---:|
| ₹5,000 million | ₹500 crore |
| ₹12 billion | ₹1,200 crore |

Normalization must preserve the original value and unit alongside the normalized value.

Additional considerations:

- Align fiscal years.
- Distinguish standalone and consolidated figures.
- Preserve metric definitions.
- Avoid comparing values with incompatible reporting scopes.
- Record any conversion or normalization applied.

## 9. Structured Data Storage – SQLite

After cleaning and normalization, extracted metrics are stored in a structured SQLite database.

SQLite provides persistent local storage without requiring a separate database server.

Example record:

```json
{
  "company": "HCLTech",
  "fiscal_year": "2025-26",
  "metric": "Revenue from Operations",
  "original_value": 125000,
  "original_unit": "INR million",
  "normalized_value": 12500,
  "normalized_unit": "INR crore",
  "report_name": "Annual Report",
  "page_number": 42
}
```

The values are illustrative.

### Why SQLite?

- Lightweight and locally available.
- Structured storage for numerical data.
- Supports SQL queries.
- Useful for company-wise and metric-wise comparisons.
- Does not require a cloud database.

Every stored metric must retain its original source reference.

## 10. Comparison Engine – Python

The comparison engine reads normalized financial and operational metrics from SQLite.

Its responsibilities include:

1. Fetching metrics for the selected companies.
2. Matching comparable metrics.
3. Checking fiscal-year consistency.
4. Handling missing values.
5. Calculating differences and percentage changes.
6. Generating comparison tables.
7. Preparing data for visualizations.

Example:

| Metric | HCLTech | Infosys | TCS |
|---|---:|---:|---:|
| Revenue | Value A | Value B | Value C |
| Operating margin | Value A | Value B | Value C |
| Headcount | Value A | Value B | Value C |
| Attrition | Value A | Value B | Value C |

Actual values will be populated from the uploaded annual reports.

### Comparison Calculations

Absolute difference:

\[
Difference=A-B
\]

Percentage difference:

\[
Percentage\ Difference=
\frac{A-B}{B}\times100
\]

The comparison engine must handle zero denominators, missing values, and incompatible metrics appropriately.

## 11. Comparison Tables

The comparison engine generates structured tables for display in Streamlit.

Each table should include:

- Metric name.
- Company-wise values.
- Fiscal year.
- Unit.
- Source report.
- Page number.

Users should be able to inspect the source of each displayed value.

## 12. Interactive Visualizations – Plotly

Plotly will be used to generate interactive charts from the normalized comparison data.

Proposed visualizations:

| Chart | Purpose |
|---|---|
| Grouped bar chart | Compare revenue across companies |
| Bar chart | Compare operating profit |
| Bar chart | Compare operating margins |
| Bar chart | Compare employee headcount |
| Bar chart | Compare attrition rates |
| Pie/donut chart | Visualize geographical revenue distribution |
| Stacked bar chart | Compare business segment revenue |

Charts should display:

- Company names.
- Metric values.
- Units.
- Fiscal year.
- Clear labels and legends.

Where appropriate, chart elements should provide access to source-page information.

Avoid plotting incomparable metrics or mixing different fiscal years without clearly indicating the mismatch.

## 13. Streamlit Comparison Dashboard

The dashboard will display the results of the comparison pipeline.

Proposed dashboard layout:

1. Company selection and report information.
2. Financial performance comparison.
3. Workforce comparison.
4. Geographic and business segment comparison.
5. Interactive comparison charts.
6. Source and page references.

The dashboard should make it easy to compare companies without requiring users to manually inspect hundreds of pages.

### Comparison Pipeline Architecture

```mermaid
flowchart TD
    A[Streamlit PDF Upload] --> B[PDF Validation]

    B --> C[Text Extraction - PyMuPDF]
    B --> D[Table Extraction - pdfplumber]

    C --> E[Cleaning and Processing]
    D --> E

    E --> F[Normalize Values and Units]

    F --> G[Structured Data Storage - SQLite]

    G --> H[Python Comparison Engine]

    H --> I[Comparison Tables]
    H --> J[Plotly Charts]

    I --> K[Streamlit Comparison Dashboard]
    J --> K
```

---

# PART C: QUESTION ANSWERING SYSTEM (R2)

## 14. Question Answering Architecture

The QA system follows a Hybrid Retrieval-Augmented Generation approach.

### 14.1 Document Chunking

The extracted report text is divided into smaller passages.

Initial configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 700 tokens |
| Chunk overlap | 120 tokens |
| Chunk boundary | Paragraph-aware |
| Metadata | Company, year, page, section |

Every chunk retains its original source metadata.

### 14.2 Embedding Generation

**Model: sentence-transformers/all-MiniLM-L6-v2**

The embedding model converts document chunks into 384-dimensional numerical vectors.

Characteristics:

- Open-source.
- Free to use.
- Runs locally.
- No external embedding API required.

Document embeddings are generated during ingestion and stored for subsequent retrieval.

### 14.3 ChromaDB – Vector Database

ChromaDB stores:

- Document embeddings.
- Original chunk text.
- Chunk identifiers.
- Company metadata.
- Fiscal year.
- Page numbers.

We use local persistent storage through ChromaDB's PersistentClient.

### 14.4 BM25 – Keyword Retrieval

BM25 is a probabilistic information retrieval algorithm.

It ranks document chunks based on:

- Term frequency.
- Inverse document frequency.
- Document length normalization.

Implementation: `rank-bm25`.

### 14.5 Semantic Retrieval

ChromaDB performs vector similarity search.

It retrieves passages whose embeddings are semantically similar to the user's question.

### 14.6 Reciprocal Rank Fusion (RRF)

BM25 and semantic retrieval produce separate ranked result lists.

RRF combines these lists into a unified ranking.

\[
RRF(d)=\sum_{r\in R}\frac{1}{k+rank_r(d)}
\]

The initial smoothing constant is 60.

### 14.7 Cross-Encoder Re-ranking

Proposed model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The Cross-Encoder evaluates the relationship between the query and each retrieved passage and generates relevance scores.

### 14.8 LLM Answer Generation

Candidate models:

- Gemini Flash
- GPT-OSS-120B through Groq

The LLM generates answers using only the retrieved annual-report evidence.

### 14.9 Evidence and Citation Validation

The validation layer checks:

- Whether factual claims are supported.
- Whether citation IDs exist.
- Whether company attribution is correct.
- Whether page references match original metadata.
- Whether evidence is sufficient to answer the question.

If evidence is insufficient, the system returns an explicit refusal.

## 15. Question Answering Data Flow

```mermaid
flowchart TD
    A[User Question] --> B[Query Processing]

    B --> C[Query Embedding]
    B --> D[BM25 Keyword Search]

    C --> E[ChromaDB Semantic Search]

    D --> F[RRF Fusion]
    E --> F

    F --> G[Cross-Encoder Re-ranking]
    G --> H[Evidence Validation]

    H --> I{Sufficient Evidence?}

    I -->|Yes| J[LLM Answer Generation]
    I -->|No| K[Not Found Response]

    J --> L[Citation Validation]
    L --> M[Final Answer with Citations]

    K --> N[Final Refusal]

    M --> O[Streamlit Dashboard]
    N --> O
```

---

## 16. Proposed Repository Structure

```text
annual-report-intelligence/
│
├── app.py
│
├── document_processing/
│   ├── __init__.py
│   ├── validation.py
│   ├── pdf_extractor.py
│   ├── table_extractor.py
│   ├── text_cleaner.py
│   ├── normalizer.py
│   └── chunker.py
│
├── comparison/
│   ├── __init__.py
│   ├── metric_extractor.py
│   ├── structured_storage.py
│   ├── comparison_engine.py
│   ├── comparison_tables.py
│   └── chart_generator.py
│
├── question_answering/
│   ├── __init__.py
│   ├── embeddings/
│   │   └── embedding_model.py
│   │
│   ├── vector_store/
│   │   └── chroma_store.py
│   │
│   ├── retrieval/
│   │   ├── bm25_retriever.py
│   │   ├── semantic_retriever.py
│   │   ├── rrf.py
│   │   ├── hybrid_retriever.py
│   │   └── reranker.py
│   │
│   ├── answering/
│   │   ├── query_processor.py
│   │   ├── llm_generator.py
│   │   └── response_schema.py
│   │
│   └── validation/
│       ├── evidence_validator.py
│       └── citation_validator.py
│
├── storage/
│   ├── chroma_db/
│   └── comparison.db
│
├── data/
│   ├── uploads/
│   └── processed/
│
├── tests/
│
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

This represents the proposed complete application. Modules will be implemented incrementally.

Actual PDFs, generated indexes, database files, model caches, credentials, and virtual environments should not be committed to GitHub.

---

## 17. Local Setup and Installation

### Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd annual-report-intelligence
```

### Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file.

```env
GEMINI_API_KEY=your_api_key
GROQ_API_KEY=your_api_key
```

Only configure the provider being used.

Never commit API keys.

### Run the application

```bash
streamlit run app.py
```

---

## 18. Storage Architecture

| Component | Storage |
|---|---|
| Uploaded PDFs | Local application storage |
| Extracted text | Local processing |
| Normalized comparison metrics | SQLite |
| Document embeddings | ChromaDB |
| BM25 index | Local application storage |
| Cross-Encoder | Local inference |
| LLM | External API, depending on provider |

Ingestion and indexing should run when reports are uploaded, not every time a question is asked.

The comparison engine should read structured metrics from SQLite, while the QA system should retrieve evidence from ChromaDB and BM25.

---

## 19. Evaluation Strategy

### Retrieval Evaluation

| Metric | Purpose |
|---|---|
| Recall@5 | Relevant evidence in top five |
| Recall@10 | Relevant evidence in top ten |
| Precision@5 | Relevance of top five results |
| MRR | Position of first relevant result |
| NDCG@5 | Ranking quality |

### Question Answering Evaluation

- Answer correctness.
- Evidence faithfulness.
- Citation accuracy.
- Completeness.
- Refusal accuracy.

### Comparison Evaluation

- Numerical extraction accuracy.
- Unit normalization correctness.
- Fiscal-year consistency.
- Metric definition consistency.
- Chart traceability.

A manually verified test dataset will be used for both workflows.

---

## 20. Design Decisions and Constraints

1. Official annual reports are the sole evidence source for question answering.
2. External news, broker reports, and websites are excluded.
3. Machine-readable PDFs are preferred.
4. Local embeddings and vector storage reduce dependency on paid APIs.
5. Hybrid retrieval combines exact keyword matching and semantic search.
6. Citation metadata is generated from stored source information.
7. Structured financial metrics are stored separately from unstructured document chunks.
8. Financial comparisons must disclose differences in reporting periods, units, and definitions.
9. Unsupported questions must result in an explicit refusal.
10. The comparison engine and question-answering engine share document ingestion but maintain separate downstream processing pipelines.

---

## 21. Expected Outcome

The final application will provide two complementary capabilities:

**Company Comparison Dashboard (R1)**

Users can compare three IT companies through normalized financial and operational metrics, structured comparison tables, and interactive Plotly charts.

**Question Answering System (R2)**

Users can ask natural-language questions about the uploaded annual reports and receive evidence-grounded answers with verifiable page citations.

The two workflows share a common document-processing foundation but use different downstream architectures optimized for their respective tasks.

**Our goal is not just to generate answers or charts, but to make every result traceable to the original annual reports.**

---

## 22. Acknowledgements and References

- Official company investor-relations annual reports.
- NSE and BSE exchange filings.
- PyMuPDF documentation.
- pdfplumber documentation.
- Sentence Transformers documentation.
- ChromaDB documentation.
- Rank-BM25 documentation.
- Hugging Face model documentation.
- Streamlit documentation.
- Plotly documentation.
- SQLite documentation.

Developed as part of the HCLTech AI Hackathon at NIT Kurukshetra.
