# Ontario Earthwork & Site Servicing Estimator (AI Drawing Takeoff)

Production-ready Streamlit estimator with an AI-powered drawing quantity takeoff workflow for earthwork and site servicing.

## Folder Structure

```text
.
├── app.py                # Streamlit UI + estimator + takeoff tab integration
├── takeoff_engine.py     # PDF/image parsing, tiling, multimodal calls, schema parsing
├── requirements.txt      # Python dependencies
└── README.md             # Setup and usage
```

## Features

- Upload multiple **PDF/PNG/JPG/TIFF** files (up to 50 MB total).
- Auto-render multi-page PDFs using **PyMuPDF** (300 DPI target, long side clamped to 2000 px).
- Large drawing support via overlapping tiles.
- AI extraction with strict structured schema (Pydantic + Instructor).
- Confidence-based review table (high/medium/low).
- One-click **Apply All to Estimate** into earthwork and site servicing sections.
- Full audit log of model/provider/timestamp/sources.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## API Keys

Create `.env` (or export env vars in shell):

```bash
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
```

## Run

```bash
streamlit run app.py
```

## Vision Prompt

The exact system prompt used by the takeoff engine is defined in `takeoff_engine.py` as `SYSTEM_PROMPT`.
