"""AI-powered drawing takeoff engine for Streamlit estimator.

This module handles:
- PDF/image ingestion
- Rendering drawings to model-friendly images
- Optional tiling for large pages
- Multimodal prompting with strict JSON schema extraction
- Result parsing and mapping to estimator quantities
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import fitz  # PyMuPDF
from PIL import Image
from pydantic import BaseModel, Field

try:
    import instructor
except ImportError:  # pragma: no cover
    instructor = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    from anthropic import Anthropic
except ImportError:  # pragma: no cover
    Anthropic = None


SYSTEM_PROMPT = """
You are a senior Ontario, Canada civil estimator with 15+ years in earthwork and site servicing.
You are reviewing site drawings and must extract quantities for tender-level conceptual estimating.

PRIMARY RESPONSIBILITIES:
1) Read legends, notes, title blocks, contour labels, scale bars, and utility labels.
2) Detect and confirm drawing scale using scale bar OR stated scale text.
3) Estimate/compute earthwork and servicing quantities from available evidence.
4) Output STRICT JSON only using the provided schema fields; do not add unknown fields.
5) Provide confidence scores (0.0-1.0) for each extracted quantity.
6) Include assumptions where measurements must be inferred.

DRAWING INTERPRETATION RULES:
- Validate metric units first; convert imperial to metric if needed.
- For cut/fill, prefer explicit tabulated quantities on plan; otherwise infer from contours/grades.
- If contour-based inference is required, explain method briefly (average-end-area, grid/spot estimate, etc.).
- Trench lengths must be split by utility type: sanitary, storm, watermain, hydro, gas, telecom.
- Identify average trench depth/width from notes, typical sections, or standards references on the plan.
- Capture over-excavation and bedding volumes when called out or infer from trench dimensions.
- Flag rock, unsuitable, or contaminated soil areas if symbols/notes indicate them.
- Extract haul distances if noted.

QUALITY RULES:
- Do not hallucinate values. If unavailable, set value=null and confidence <=0.35 with rationale.
- Keep assumptions concise and specific to drawing/page evidence.
- Include source page references in rationale where possible.

OUTPUT RULES:
- Return only valid JSON matching schema.
- Numeric values must be numbers (not strings) and use metric units in output fields.
""".strip()


class QuantityWithConfidence(BaseModel):
    value: Optional[float] = Field(default=None)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    unit: str


class UtilityTrenchItem(BaseModel):
    utility_type: Literal["sanitary", "storm", "watermain", "hydro", "gas", "telecom"]
    length_lm: QuantityWithConfidence
    avg_depth_m: QuantityWithConfidence
    avg_width_m: QuantityWithConfidence
    bedding_volume_m3: Optional[QuantityWithConfidence] = None
    over_excavation_volume_m3: Optional[QuantityWithConfidence] = None


class DrawingTakeoffResult(BaseModel):
    total_site_area_m2: QuantityWithConfidence
    total_site_area_acres: QuantityWithConfidence
    topsoil_stripping_area_m2: QuantityWithConfidence
    topsoil_stripping_volume_m3: QuantityWithConfidence
    cut_volume_m3_bank: QuantityWithConfidence
    fill_volume_m3_compacted: QuantityWithConfidence
    net_cut_fill_balance_m3_adjusted: QuantityWithConfidence
    existing_average_grade_m: QuantityWithConfidence
    proposed_average_grade_m: QuantityWithConfidence
    stockpile_volume_m3: QuantityWithConfidence
    haul_distance_km: QuantityWithConfidence
    rock_area_m2: QuantityWithConfidence
    contaminated_soil_area_m2: QuantityWithConfidence
    detected_scale_text: str
    scale_confidence: float = Field(ge=0.0, le=1.0)
    utilities: List[UtilityTrenchItem]
    assumptions: List[str] = Field(default_factory=list)


@dataclass
class RenderedPage:
    source_name: str
    page_label: str
    image: Image.Image
    extracted_text: str


@dataclass
class EngineConfig:
    provider: Literal["openai", "anthropic"] = "openai"
    model: str = "gpt-4o"
    max_long_side_px: int = 2000
    render_dpi: int = 300
    tile_overlap_px: int = 128
    tile_size_px: int = 1600


class TakeoffEngine:
    def __init__(self, config: EngineConfig):
        self.config = config

    def process_uploads(self, uploads: Sequence[Any]) -> List[RenderedPage]:
        pages: List[RenderedPage] = []
        for upl in uploads:
            name = getattr(upl, "name", "upload")
            data = upl.getvalue()
            if name.lower().endswith(".pdf"):
                pages.extend(self._render_pdf_pages(name, data))
            else:
                img = Image.open(io.BytesIO(data)).convert("RGB")
                pages.append(
                    RenderedPage(
                        source_name=name,
                        page_label="Image 1",
                        image=self._resize_long_side(img),
                        extracted_text="",
                    )
                )
        return pages

    def run_takeoff(self, pages: Sequence[RenderedPage]) -> Tuple[DrawingTakeoffResult, Dict[str, Any]]:
        encoded_pages = []
        for p in pages:
            encoded_pages.append(
                {
                    "name": p.source_name,
                    "page": p.page_label,
                    "text_layer": p.extracted_text[:15000],
                    "tiles": [self._encode_image_to_data_url(tile) for tile in self._tile_image(p.image)],
                }
            )

        payload = {
            "instruction": "Extract all required earthwork/site servicing quantities from these drawings.",
            "pages": encoded_pages,
        }

        result = self._call_model(payload)
        audit = {
            "provider": self.config.provider,
            "model": self.config.model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sources": [f"{p.source_name} - {p.page_label}" for p in pages],
        }
        return result, audit

    def _call_model(self, payload: Dict[str, Any]) -> DrawingTakeoffResult:
        if self.config.provider == "openai":
            return self._call_openai(payload)
        return self._call_anthropic(payload)

    def _call_openai(self, payload: Dict[str, Any]) -> DrawingTakeoffResult:
        if OpenAI is None or instructor is None:
            raise RuntimeError("OpenAI/instructor packages are not installed.")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        client = instructor.from_openai(OpenAI(api_key=api_key), mode=instructor.Mode.JSON)
        resp = client.chat.completions.create(
            model=self.config.model,
            response_model=DrawingTakeoffResult,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload)},
            ],
        )
        return resp

    def _call_anthropic(self, payload: Dict[str, Any]) -> DrawingTakeoffResult:
        if Anthropic is None:
            raise RuntimeError("Anthropic package is not installed.")
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")

        client = Anthropic(api_key=api_key)
        content = client.messages.create(
            model=self.config.model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            temperature=0,
            messages=[{"role": "user", "content": json.dumps(payload)}],
        )
        text_blocks = [b.text for b in content.content if getattr(b, "type", "") == "text"]
        parsed = json.loads("\n".join(text_blocks))
        return DrawingTakeoffResult.model_validate(parsed)

    def _render_pdf_pages(self, filename: str, data: bytes) -> List[RenderedPage]:
        doc = fitz.open(stream=data, filetype="pdf")
        pages: List[RenderedPage] = []
        for i, page in enumerate(doc):
            zoom = self.config.render_dpi / 72
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img = self._resize_long_side(img)
            text_layer = page.get_text("text")
            pages.append(
                RenderedPage(
                    source_name=filename,
                    page_label=f"Page {i + 1}",
                    image=img,
                    extracted_text=text_layer,
                )
            )
        doc.close()
        return pages

    def _resize_long_side(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        long_side = max(w, h)
        if long_side <= self.config.max_long_side_px:
            return image
        scale = self.config.max_long_side_px / long_side
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return image.resize(new_size, Image.Resampling.LANCZOS)

    def _tile_image(self, image: Image.Image) -> List[Image.Image]:
        w, h = image.size
        if max(w, h) <= self.config.tile_size_px:
            return [image]

        stride = self.config.tile_size_px - self.config.tile_overlap_px
        x_steps = max(1, math.ceil((w - self.config.tile_overlap_px) / stride))
        y_steps = max(1, math.ceil((h - self.config.tile_overlap_px) / stride))

        tiles: List[Image.Image] = []
        for yi in range(y_steps):
            for xi in range(x_steps):
                left = min(xi * stride, max(0, w - self.config.tile_size_px))
                upper = min(yi * stride, max(0, h - self.config.tile_size_px))
                right = min(w, left + self.config.tile_size_px)
                lower = min(h, upper + self.config.tile_size_px)
                tiles.append(image.crop((left, upper, right, lower)))
        return tiles

    @staticmethod
    def _encode_image_to_data_url(image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"


def to_editable_rows(result: DrawingTakeoffResult) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def add_row(label: str, q: QuantityWithConfidence, key: str) -> None:
        rows.append(
            {
                "key": key,
                "quantity": label,
                "value": q.value,
                "unit": q.unit,
                "confidence": q.confidence,
                "rationale": q.rationale,
                "status": confidence_bucket(q.confidence),
            }
        )

    add_row("Total site area", result.total_site_area_m2, "earthwork.total_site_area_m2")
    add_row("Topsoil stripping area", result.topsoil_stripping_area_m2, "earthwork.topsoil_stripping_area_m2")
    add_row("Topsoil stripping volume", result.topsoil_stripping_volume_m3, "earthwork.topsoil_stripping_volume_m3")
    add_row("Cut volume (bank)", result.cut_volume_m3_bank, "earthwork.cut_volume_m3_bank")
    add_row("Fill volume (compacted)", result.fill_volume_m3_compacted, "earthwork.fill_volume_m3_compacted")
    add_row("Net cut/fill balance (adjusted)", result.net_cut_fill_balance_m3_adjusted, "earthwork.net_cut_fill_balance_m3_adjusted")
    add_row("Existing avg grade", result.existing_average_grade_m, "earthwork.existing_average_grade_m")
    add_row("Proposed avg grade", result.proposed_average_grade_m, "earthwork.proposed_average_grade_m")
    add_row("Stockpile volume", result.stockpile_volume_m3, "earthwork.stockpile_volume_m3")
    add_row("Haul distance", result.haul_distance_km, "earthwork.haul_distance_km")
    add_row("Rock area", result.rock_area_m2, "earthwork.rock_area_m2")
    add_row("Contaminated area", result.contaminated_soil_area_m2, "earthwork.contaminated_soil_area_m2")

    for util in result.utilities:
        prefix = f"servicing.{util.utility_type}"
        add_row(f"{util.utility_type.title()} trench length", util.length_lm, f"{prefix}.length_lm")
        add_row(f"{util.utility_type.title()} avg trench depth", util.avg_depth_m, f"{prefix}.avg_depth_m")
        add_row(f"{util.utility_type.title()} avg trench width", util.avg_width_m, f"{prefix}.avg_width_m")
        if util.bedding_volume_m3:
            add_row(f"{util.utility_type.title()} bedding volume", util.bedding_volume_m3, f"{prefix}.bedding_volume_m3")
        if util.over_excavation_volume_m3:
            add_row(
                f"{util.utility_type.title()} over-ex volume",
                util.over_excavation_volume_m3,
                f"{prefix}.over_excavation_volume_m3",
            )

    return rows


def confidence_bucket(score: float) -> str:
    if score >= 0.8:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"
