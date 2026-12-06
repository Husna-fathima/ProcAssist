import argparse
import asyncio
import base64
import io
import json
import math
import os
import re
import time
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from api.services.reconciliation_service import PROMPT_VERSION, reconciliation_service
from api.services.voice_service import voice_service

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "procurement_phase1_dataset")
GT_PATH = os.path.join(DATASET_DIR, "ground_truth", "ground_truth.json")
REPORT_PATH = os.path.join(DATASET_DIR, "ground_truth", "eval_report.json")
ABLATION_PATH = os.path.join(DATASET_DIR, "ground_truth", "ablation_report.json")

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100,
}


class NaiveRow(BaseModel):
    row_id: int
    sku: str = ""
    ordered_qty: float = 0.0
    received_qty: float = 0.0
    unit_price: float = 0.0
    status: str = Field("auto_approved", description="auto_approved or flagged_for_review")


class NaiveOutput(BaseModel):
    rows: List[NaiveRow] = Field(default_factory=list)


def _extract_numbers(text: str) -> List[float]:
    """Extract numeric tokens, normalizing common English number words first."""
    normalized = (text or "").lower()
    for word, val in WORD_NUMBERS.items():
        normalized = re.sub(rf"\b{word}\b", str(val), normalized)
    return [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", normalized)]


def _ordered_subsequence_matches(expected: List[float], actual: List[float]) -> int:
    idx = 0
    matched = 0
    for exp in expected:
        while idx < len(actual):
            if actual[idx] == exp:
                matched += 1
                idx += 1
                break
            idx += 1
    return matched


def _nearest_rank_p95(values: List[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(0.95 * len(s)) - 1))
    return round(s[idx], 1)


async def _run_naive_baseline(img_b64: str, audio_bytes: bytes, audio_name: str, follow_up: str) -> Dict[str, Any]:
    """Single-prompt baseline without RAG price memo, deterministic rules, or no-guess ambiguity guard."""
    t0 = time.perf_counter()
    buf = io.BytesIO(audio_bytes)
    buf.name = audio_name
    transcript, _ = await voice_service.atranscribe_audio(buf)

    resp = await reconciliation_service.client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Read the delivery note image, voice transcript, and follow-up text. "
                    "Output the final reconciled rows and decide whether each row is auto_approved or flagged_for_review."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Transcript: {transcript}\nFollow-up: {follow_up}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
        response_format=NaiveOutput,
    )
    parsed = resp.choices[0].message.parsed or NaiveOutput()
    return {
        "rows": parsed.rows,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


async def evaluate() -> Dict[str, Any]:
    reconciliation_service.preload_vectorstore()
    with open(GT_PATH, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    doc_fields_total = doc_fields_correct = 0
    sku_total = sku_correct = 0
    recv_qty_total = recv_qty_correct = 0
    acc_qty_total = acc_qty_correct = 0
    asr_total = asr_correct = 0
    link_total = link_correct = 0
    price_total = price_correct = 0

    actual_exceptions = 0
    detected_exceptions = 0
    false_auto_approvals = 0
    missing_exception_preds = 0

    pred_auto_total = pred_auto_correct = 0
    pred_flagged_total = pred_flagged_correct = 0

    latencies_ms: List[float] = []
    stage_latency_sums: Dict[str, float] = {}
    total_gpt4o_cost_usd = 0.0
    per_scenario_results = []

    for sc in scenarios:
        doc_id = sc["doc_id"]
        img_path = os.path.join(DATASET_DIR, sc["image_file"])
        wav_path = os.path.join(DATASET_DIR, sc["audio_file"])
        txt_path = os.path.join(DATASET_DIR, sc["follow_up_file"])

        with open(img_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()
        with open(txt_path, "r", encoding="utf-8") as f:
            follow_up = f.read().strip()

        print(f"[{doc_id}] Running {sc['scenario']}...")
        result = await reconciliation_service.reconcile(
            image_base64=img_b64,
            mime_type="image/jpeg",
            audio_bytes=audio_bytes,
            audio_filename=os.path.basename(wav_path),
            follow_up_text=follow_up,
        )

        latencies_ms.append(result.stage_latencies_ms.get("total_ms", 0.0))
        for k, v in result.stage_latencies_ms.items():
            stage_latency_sums[k] = stage_latency_sums.get(k, 0.0) + v
        total_gpt4o_cost_usd += result.estimated_cost_usd

        pred_by_row = {r.row_id: r for r in result.rows}
        gt_items_by_row = {item["row_id"]: item for item in sc["items"]}

        # 1. Document extraction & SKU accuracy
        for row_id, gt_item in gt_items_by_row.items():
            pred = pred_by_row.get(row_id)
            doc_fields_total += 2
            sku_total += 1
            if pred:
                if pred.ordered_qty == gt_item["ordered_qty"]:
                    doc_fields_correct += 1
                if pred.document_received_qty == gt_item["doc_delivered_qty"]:
                    doc_fields_correct += 1
                if (pred.sku or "").strip().upper() == gt_item["sku"].strip().upper():
                    sku_correct += 1

        # 2. Row-level outcome checks
        for gt_out in sc["expected_row_outcomes"]:
            row_id = gt_out["row_id"]
            pred = pred_by_row.get(row_id)

            if gt_out["status"] == "flagged_for_review":
                actual_exceptions += 1
                if pred is None:
                    missing_exception_preds += 1
                elif pred.status == "flagged_for_review":
                    detected_exceptions += 1
                elif pred.status == "auto_approved":
                    false_auto_approvals += 1

            if pred:
                if pred.status == "auto_approved":
                    pred_auto_total += 1
                    if gt_out["status"] == "auto_approved":
                        pred_auto_correct += 1
                elif pred.status == "flagged_for_review":
                    pred_flagged_total += 1
                    if gt_out["status"] == "flagged_for_review":
                        pred_flagged_correct += 1

            if "received_qty" in gt_out:
                recv_qty_total += 1
                if pred and pred.received_qty == gt_out["received_qty"]:
                    recv_qty_correct += 1

            if "accepted_qty" in gt_out:
                acc_qty_total += 1
                if pred and pred.accepted_qty == gt_out["accepted_qty"]:
                    acc_qty_correct += 1

            if "policy_unit_price" in gt_out:
                price_total += 1
                if pred and pred.policy_unit_price == gt_out["policy_unit_price"]:
                    price_correct += 1

            # Full row-linking check: verify all mutated fields + SKU + status on target row
            is_voice_mutated = any(k in gt_out for k in ("damaged_units", "damaged_pallets", "candidate_numbers")) or (
                "received_qty" in gt_out and gt_out["received_qty"] != gt_items_by_row[row_id]["ordered_qty"]
            )
            if is_voice_mutated:
                link_total += 1
                if pred:
                    qty_ok = ("received_qty" not in gt_out) or (pred.received_qty == gt_out["received_qty"])
                    dmg_u_ok = ("damaged_units" not in gt_out) or (pred.damaged_units == gt_out["damaged_units"])
                    dmg_p_ok = ("damaged_pallets" not in gt_out) or (pred.damaged_pallets == gt_out["damaged_pallets"])
                    cand_ok = ("candidate_numbers" not in gt_out) or (
                        set(gt_out["candidate_numbers"]).issubset(set(pred.candidate_numbers))
                    )
                    sku_ok = ("sku" not in gt_out) or (
                        (pred.sku or "").strip().upper() == gt_out["sku"].strip().upper()
                    )
                    status_ok = pred.status == gt_out["status"]
                    if qty_ok and dmg_u_ok and dmg_p_ok and cand_ok and sku_ok and status_ok:
                        link_correct += 1

        # 3. Normalized ASR number accuracy
        script_nums = _extract_numbers(sc["voice_script"])
        doc_num = float(doc_id.split("-")[1])
        expected_spoken = [n for n in script_nums if n != doc_num]
        if expected_spoken:
            transcript_nums = _extract_numbers(result.transcript or "")
            asr_total += len(expected_spoken)
            asr_correct += _ordered_subsequence_matches(expected_spoken, transcript_nums)

        per_scenario_results.append({
            "doc_id": doc_id,
            "scenario": sc["scenario"],
            "expected_status": sc["expected_status"],
            "actual_status": result.status,
            "expected_auto_approved": sc["expected_auto_approved"],
            "actual_auto_approved": result.auto_approved_count,
            "expected_flagged": sc["expected_flagged"],
            "actual_flagged": result.flagged_count,
            "transcript": result.transcript,
            "stage_latencies_ms": result.stage_latencies_ms,
            "estimated_gpt4o_cost_usd": result.estimated_cost_usd,
        })

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100, 1) if den else 0.0

    avg_lat = round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else 0.0
    avg_stages = {k: round(v / len(scenarios), 1) for k, v in stage_latency_sums.items()} if scenarios else {}

    summary = {
        "sample_size": len(scenarios),
        "prompt_version": PROMPT_VERSION,
        "document_extraction_accuracy_pct": _pct(doc_fields_correct, doc_fields_total),
        "sku_accuracy_pct": _pct(sku_correct, sku_total),
        "received_qty_accuracy_pct": _pct(recv_qty_correct, recv_qty_total),
        "accepted_qty_accuracy_pct": _pct(acc_qty_correct, acc_qty_total),
        "asr_number_accuracy_pct": _pct(asr_correct, asr_total),
        "row_linking_accuracy_pct": _pct(link_correct, link_total),
        "price_validation_accuracy_pct": _pct(price_correct, price_total),
        "exception_recall_pct": _pct(detected_exceptions, actual_exceptions),
        "exception_recall_detail": f"{detected_exceptions}/{actual_exceptions}",
        "exception_false_approval_rate_pct": _pct(false_auto_approvals, actual_exceptions),
        "exception_false_approval_detail": f"{false_auto_approvals}/{actual_exceptions}",
        "missing_exception_predictions": missing_exception_preds,
        "auto_approval_precision_pct": _pct(pred_auto_correct, pred_auto_total),
        "auto_approval_precision_detail": f"{pred_auto_correct}/{pred_auto_total}",
        "exception_precision_pct": _pct(pred_flagged_correct, pred_flagged_total),
        "exception_precision_detail": f"{pred_flagged_correct}/{pred_flagged_total}",
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": _nearest_rank_p95(latencies_ms),
        "avg_stage_latencies_ms": avg_stages,
        "total_gpt4o_cost_usd": round(total_gpt4o_cost_usd, 5),
        "scenarios": per_scenario_results,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    for k, v in summary.items():
        if k != "scenarios":
            print(f"  {k}: {v}")
    print(f"Saved full report to {REPORT_PATH}")
    return summary


async def evaluate_ablation() -> Dict[str, Any]:
    """Compare Naive Single-Prompt Baseline vs Proposed Cross-Modal Engine on identical scenarios & metrics."""
    with open(GT_PATH, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    proposed_summary = await evaluate()

    b_qty_total = b_qty_correct = 0
    b_exc_total = b_exc_detected = b_false_auto = b_missing_exc = 0
    b_auto_total = b_auto_correct = b_flag_total = b_flag_correct = 0
    b_latencies: List[float] = []
    baseline_scenarios = []

    for sc in scenarios:
        img_path = os.path.join(DATASET_DIR, sc["image_file"])
        wav_path = os.path.join(DATASET_DIR, sc["audio_file"])
        txt_path = os.path.join(DATASET_DIR, sc["follow_up_file"])

        with open(img_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()
        with open(txt_path, "r", encoding="utf-8") as f:
            follow_up = f.read().strip()

        print(f"[BASELINE {sc['doc_id']}] Running...")
        base_out = await _run_naive_baseline(img_b64, audio_bytes, os.path.basename(wav_path), follow_up)
        b_latencies.append(base_out["latency_ms"])
        pred_map = {r.row_id: r for r in base_out["rows"]}

        for gt_out in sc["expected_row_outcomes"]:
            pred = pred_map.get(gt_out["row_id"])
            if gt_out["status"] == "flagged_for_review":
                b_exc_total += 1
                if pred is None:
                    b_missing_exc += 1
                elif pred.status == "flagged_for_review":
                    b_exc_detected += 1
                elif pred.status == "auto_approved":
                    b_false_auto += 1
            if pred:
                if pred.status == "auto_approved":
                    b_auto_total += 1
                    if gt_out["status"] == "auto_approved":
                        b_auto_correct += 1
                elif pred.status == "flagged_for_review":
                    b_flag_total += 1
                    if gt_out["status"] == "flagged_for_review":
                        b_flag_correct += 1
            if "received_qty" in gt_out:
                b_qty_total += 1
                if pred and pred.received_qty == gt_out["received_qty"]:
                    b_qty_correct += 1

        baseline_scenarios.append({
            "doc_id": sc["doc_id"],
            "latency_ms": base_out["latency_ms"],
            "rows": [r.model_dump() for r in base_out["rows"]],
        })

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100, 1) if den else 0.0

    baseline_summary = {
        "sample_size": len(scenarios),
        "received_qty_accuracy_pct": _pct(b_qty_correct, b_qty_total),
        "exception_recall_pct": _pct(b_exc_detected, b_exc_total),
        "exception_recall_detail": f"{b_exc_detected}/{b_exc_total}",
        "exception_false_approval_rate_pct": _pct(b_false_auto, b_exc_total),
        "exception_false_approval_detail": f"{b_false_auto}/{b_exc_total}",
        "missing_exception_predictions": b_missing_exc,
        "auto_approval_precision_pct": _pct(b_auto_correct, b_auto_total),
        "auto_approval_precision_detail": f"{b_auto_correct}/{b_auto_total}",
        "exception_precision_pct": _pct(b_flag_correct, b_flag_total),
        "exception_precision_detail": f"{b_flag_correct}/{b_flag_total}",
        "avg_latency_ms": round(sum(b_latencies) / len(b_latencies), 1) if b_latencies else 0.0,
        "p95_latency_ms": _nearest_rank_p95(b_latencies),
        "scenarios": baseline_scenarios,
    }
    ablation = {"naive_baseline": baseline_summary, "proposed_cross_modal": proposed_summary}
    with open(ABLATION_PATH, "w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2)

    keys = [
        "sample_size",
        "received_qty_accuracy_pct",
        "exception_recall_pct",
        "exception_recall_detail",
        "exception_false_approval_rate_pct",
        "exception_false_approval_detail",
        "auto_approval_precision_pct",
        "exception_precision_pct",
        "avg_latency_ms",
        "p95_latency_ms",
    ]
    print("\n=== ABLATION COMPARISON ===")
    print("Naive Baseline :", {k: baseline_summary[k] for k in keys})
    print("Proposed Engine:", {k: proposed_summary[k] for k in keys})
    return ablation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", action="store_true", help="Run Naive Baseline vs Proposed Engine ablation")
    args = parser.parse_args()
    if args.ablation:
        asyncio.run(evaluate_ablation())
    else:
        asyncio.run(evaluate())
