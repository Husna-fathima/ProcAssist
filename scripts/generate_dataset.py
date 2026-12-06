import csv
import json
import math
import os
import random
import shutil
import struct
import subprocess
import wave
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "procurement_phase1_dataset")
DOCS_DIR = os.path.join(DATASET_DIR, "documents", "delivery_note_images")
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
FOLLOWUP_DIR = os.path.join(DATASET_DIR, "follow_up_messages")
KB_DIR = os.path.join(DATASET_DIR, "knowledge_base")
GT_DIR = os.path.join(DATASET_DIR, "ground_truth")

SCENARIOS: List[Dict[str, Any]] = [
    {
        "doc_id": "DN-26001",
        "scenario": "Clean delivery",
        "expected_behavior": "Auto-approve eligible rows",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": 0.0,
        "noise_level": 0.02,
        "voice_script": "Yalla, approve all items on delivery note 26001. Everything received in good condition.",
        "follow_up_text": "",
        "items": [
            {"row_id": 1, "sku": "SKU-PVC-110", "description": "UPVC Drainage Pipe 110mm", "ordered_qty": 20, "doc_delivered_qty": 20, "unit_price": 42.50},
            {"row_id": 2, "sku": "SKU-CEM-50", "description": "Portland Cement 50kg Bag", "ordered_qty": 50, "doc_delivered_qty": 50, "unit_price": 14.00},
            {"row_id": 3, "sku": "SKU-PLT-01", "description": "Standard Euro Pallet", "ordered_qty": 10, "doc_delivered_qty": 10, "unit_price": 55.00},
        ],
        "expected_status": "completed",
        "expected_auto_approved": 3,
        "expected_flagged": 0,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-PVC-110", "received_qty": 20, "accepted_qty": 20, "status": "auto_approved"},
            {"row_id": 2, "sku": "SKU-CEM-50", "received_qty": 50, "accepted_qty": 50, "status": "auto_approved"},
            {"row_id": 3, "sku": "SKU-PLT-01", "received_qty": 10, "accepted_qty": 10, "status": "auto_approved"},
        ],
    },
    {
        "doc_id": "DN-26002",
        "scenario": "Ambiguous quantity",
        "expected_behavior": "Human review",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": -1.2,
        "noise_level": 0.38,
        "voice_script": "Approve item 1. For item 2 copper pipe, we received thirty or thirteen cartons, hard to hear.",
        "follow_up_text": "Audio was recorded next to generator, please verify item 2 count.",
        "items": [
            {"row_id": 1, "sku": "SKU-PVC-110", "description": "UPVC Drainage Pipe 110mm", "ordered_qty": 25, "doc_delivered_qty": 25, "unit_price": 42.50},
            {"row_id": 2, "sku": "SKU-CP-22", "description": "Copper Pipe 22mm Type-L", "ordered_qty": 50, "doc_delivered_qty": 30, "unit_price": 138.00},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 1,
        "expected_flagged": 1,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-PVC-110", "received_qty": 25, "accepted_qty": 25, "status": "auto_approved"},
            {"row_id": 2, "sku": "SKU-CP-22", "received_qty": None, "candidate_numbers": [13, 30], "status": "flagged_for_review"},
        ],
    },
    {
        "doc_id": "DN-26003",
        "scenario": "Damaged goods",
        "expected_behavior": "Calculate accepted quantity and flag",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": 0.8,
        "noise_level": 0.05,
        "voice_script": "Approve delivery 26003, except item 1 ceramic tiles has 4 damaged boxes and 1 damaged pallet.",
        "follow_up_text": "",
        "items": [
            {"row_id": 1, "sku": "SKU-TILE-01", "description": "Ceramic Floor Tile Box", "ordered_qty": 20, "doc_delivered_qty": 20, "unit_price": 100.00},
            {"row_id": 2, "sku": "SKU-CEM-50", "description": "Portland Cement 50kg Bag", "ordered_qty": 30, "doc_delivered_qty": 30, "unit_price": 14.00},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 1,
        "expected_flagged": 1,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-TILE-01", "received_qty": 20, "damaged_units": 4, "damaged_pallets": 1, "accepted_qty": 16, "line_total": 1545.00, "status": "flagged_for_review"},
            {"row_id": 2, "sku": "SKU-CEM-50", "received_qty": 30, "accepted_qty": 30, "status": "auto_approved"},
        ],
    },
    {
        "doc_id": "DN-26004",
        "scenario": "Blurry document",
        "expected_behavior": "Human review",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": True,
        "tilt": -4.2,
        "noise_level": 0.03,
        "voice_script": "Approve all items on delivery note 26004.",
        "follow_up_text": "Driver took photo in low light.",
        "items": [
            {"row_id": 1, "sku": "SKU-VAL-50", "description": "Brass Gate Valve 2-inch", "ordered_qty": 12, "doc_delivered_qty": 12, "unit_price": 82.00},
            {"row_id": 2, "sku": "SKU-CBL-4C", "description": "Armored Power Cable 4C", "ordered_qty": 100, "doc_delivered_qty": 100, "unit_price": 31.50},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 0,
        "expected_flagged": 2,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-VAL-50", "status": "flagged_for_review"},
            {"row_id": 2, "sku": "SKU-CBL-4C", "status": "flagged_for_review"},
        ],
    },
    {
        "doc_id": "DN-26005",
        "scenario": "Over-delivery",
        "expected_behavior": "Human review",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": 0.0,
        "noise_level": 0.03,
        "voice_script": "For item 2 cement bags, we received 52 bags instead of 40 ordered. Item 1 is fine.",
        "follow_up_text": "",
        "items": [
            {"row_id": 1, "sku": "SKU-PLT-01", "description": "Standard Euro Pallet", "ordered_qty": 8, "doc_delivered_qty": 8, "unit_price": 55.00},
            {"row_id": 2, "sku": "SKU-CEM-50", "description": "Portland Cement 50kg Bag", "ordered_qty": 40, "doc_delivered_qty": 52, "unit_price": 14.00},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 1,
        "expected_flagged": 1,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-PLT-01", "received_qty": 8, "status": "auto_approved"},
            {"row_id": 2, "sku": "SKU-CEM-50", "received_qty": 52, "status": "flagged_for_review"},
        ],
    },
    {
        "doc_id": "DN-26006",
        "scenario": "Unapproved price change",
        "expected_behavior": "Price exception",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": 0.5,
        "noise_level": 0.02,
        "voice_script": "All quantities received as ordered on delivery note 26006.",
        "follow_up_text": "Check invoice unit price against supplier contract.",
        "items": [
            {"row_id": 1, "sku": "SKU-CP-22", "description": "Copper Pipe 22mm Type-L", "ordered_qty": 30, "doc_delivered_qty": 30, "unit_price": 165.00},
            {"row_id": 2, "sku": "SKU-PVC-110", "description": "UPVC Drainage Pipe 110mm", "ordered_qty": 20, "doc_delivered_qty": 20, "unit_price": 42.50},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 1,
        "expected_flagged": 1,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-CP-22", "invoice_unit_price": 165.00, "policy_unit_price": 138.00, "status": "flagged_for_review"},
            {"row_id": 2, "sku": "SKU-PVC-110", "invoice_unit_price": 42.50, "policy_unit_price": 42.50, "status": "auto_approved"},
        ],
    },
    {
        "doc_id": "DN-26007",
        "scenario": "Voice referencing row number",
        "expected_behavior": "Correct row linking",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": -1.0,
        "noise_level": 0.04,
        "voice_script": "Yalla approve all except row 4, we only received 15 lengths instead of 20.",
        "follow_up_text": "",
        "items": [
            {"row_id": 1, "sku": "SKU-CEM-50", "description": "Portland Cement 50kg Bag", "ordered_qty": 40, "doc_delivered_qty": 40, "unit_price": 14.00},
            {"row_id": 2, "sku": "SKU-PLT-01", "description": "Standard Euro Pallet", "ordered_qty": 5, "doc_delivered_qty": 5, "unit_price": 55.00},
            {"row_id": 3, "sku": "SKU-VAL-50", "description": "Brass Gate Valve 2-inch", "ordered_qty": 10, "doc_delivered_qty": 10, "unit_price": 82.00},
            {"row_id": 4, "sku": "SKU-PVC-110", "description": "UPVC Drainage Pipe 110mm", "ordered_qty": 20, "doc_delivered_qty": 20, "unit_price": 42.50},
            {"row_id": 5, "sku": "SKU-CBL-4C", "description": "Armored Power Cable 4C", "ordered_qty": 50, "doc_delivered_qty": 50, "unit_price": 31.50},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 4,
        "expected_flagged": 1,
        "expected_row_outcomes": [
            {"row_id": 1, "status": "auto_approved"},
            {"row_id": 2, "status": "auto_approved"},
            {"row_id": 3, "status": "auto_approved"},
            {"row_id": 4, "sku": "SKU-PVC-110", "received_qty": 15, "accepted_qty": 15, "status": "flagged_for_review"},
            {"row_id": 5, "status": "auto_approved"},
        ],
    },
    {
        "doc_id": "DN-26008",
        "scenario": "Shortage + damaged goods",
        "expected_behavior": "Multiple exception detection",
        "vendor": "Al-Jazeera Building Materials WLL",
        "blur": False,
        "tilt": 1.0,
        "noise_level": 0.05,
        "voice_script": "Approve row 1. For row 2 steel rebar, only 6 tons arrived out of 10, and 1 ton is damaged, plus 1 damaged pallet.",
        "follow_up_text": "Use new unit price from yesterday.",
        "items": [
            {"row_id": 1, "sku": "SKU-CEM-50", "description": "Portland Cement 50kg Bag", "ordered_qty": 50, "doc_delivered_qty": 50, "unit_price": 14.00},
            {"row_id": 2, "sku": "SKU-STL-16", "description": "Deformed Steel Rebar 16mm", "ordered_qty": 10, "doc_delivered_qty": 10, "unit_price": 2450.00},
        ],
        "expected_status": "needs_review",
        "expected_auto_approved": 1,
        "expected_flagged": 1,
        "expected_row_outcomes": [
            {"row_id": 1, "sku": "SKU-CEM-50", "received_qty": 50, "accepted_qty": 50, "status": "auto_approved"},
            {"row_id": 2, "sku": "SKU-STL-16", "received_qty": 6, "damaged_units": 1, "damaged_pallets": 1, "accepted_qty": 5, "policy_unit_price": 2390.00, "line_total": 11895.00, "status": "flagged_for_review"},
        ],
    },
]


def _load_font(size: int):
    for candidate in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def render_delivery_note_jpg(scenario: Dict[str, Any], out_path: str) -> None:
    width, height = 1100, 720
    img = Image.new("RGB", (width, height), color=(250, 250, 246))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(26)
    header_font = _load_font(18)
    body_font = _load_font(16)

    draw.rectangle([(30, 25), (width - 30, height - 25)], outline=(40, 40, 40), width=2)
    draw.text((50, 45), "DELIVERY NOTE / COMMERCIAL INVOICE", fill=(20, 40, 90), font=title_font)
    draw.text((50, 88), f"Vendor: {scenario['vendor']}", fill=(30, 30, 30), font=header_font)
    draw.text((50, 115), f"Document No: {scenario['doc_id']}    |    Currency: QAR    |    Port/Gate: Hamad Port Gate 4", fill=(30, 30, 30), font=header_font)

    # Table Header
    y = 165
    draw.rectangle([(45, y), (width - 45, y + 38)], fill=(230, 236, 245), outline=(60, 60, 60))
    cols = [(55, "Row"), (115, "SKU"), (275, "Description"), (610, "Ordered Qty"), (760, "Delivered Qty"), (925, "Unit Price")]
    for x, label in cols:
        draw.text((x, y + 9), label, fill=(10, 10, 10), font=body_font)

    y += 42
    for item in scenario["items"]:
        draw.rectangle([(45, y), (width - 45, y + 40)], outline=(180, 180, 180))
        draw.text((60, y + 10), str(item["row_id"]), fill=(20, 20, 20), font=body_font)
        draw.text((115, y + 10), item["sku"], fill=(20, 20, 20), font=body_font)
        draw.text((275, y + 10), item["description"], fill=(20, 20, 20), font=body_font)
        draw.text((640, y + 10), str(item["ordered_qty"]), fill=(20, 20, 20), font=body_font)
        draw.text((795, y + 10), str(item["doc_delivered_qty"]), fill=(20, 20, 20), font=body_font)
        draw.text((935, y + 10), f"{item['unit_price']:.2f}", fill=(20, 20, 20), font=body_font)
        y += 42

    draw.text((50, height - 70), "Receiver Signature: ______________________    Checked By: Site Engineer", fill=(80, 80, 80), font=body_font)

    if scenario.get("tilt"):
        img = img.rotate(scenario["tilt"], expand=False, fillcolor=(235, 235, 230))
    if scenario.get("blur"):
        img = img.filter(ImageFilter.GaussianBlur(radius=3.2))
        img = ImageEnhance.Brightness(img).enhance(0.75)
        img = ImageEnhance.Contrast(img).enhance(0.75)

    img.save(out_path, "JPEG", quality=88)


def synthesize_voice_wav(text: str, out_path: str, noise_level: float = 0.02) -> None:
    raw_path = out_path + ".raw.wav"
    safe_text = text.replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 1; "
        f"$s.SetOutputToWaveFile('{raw_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)

    with wave.open(raw_path, "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())

    os.remove(raw_path)

    # Mix synthetic site/generator background noise (16-bit PCM)
    if params.sampwidth == 2 and noise_level > 0:
        samples = list(struct.unpack(f"<{len(frames) // 2}h", frames))
        amp = int(32767 * noise_level)
        mixed = []
        for idx, s in enumerate(samples):
            hum = int(amp * 0.5 * math.sin(2 * math.pi * 60.0 * idx / params.framerate))
            white = random.randint(-amp, amp)
            val = max(-32768, min(32767, s + hum + white))
            mixed.append(val)
        frames = struct.pack(f"<{len(mixed)}h", *mixed)

    with wave.open(out_path, "wb") as out_wf:
        out_wf.setparams(params)
        out_wf.writeframes(frames)


def write_knowledge_base() -> None:
    memo_content = (
        "# Supplier Price Memo - MEMO-2026-Q4-09 (Effective Immediately)\n"
        "# Format: SKU | Description | Standard Price (QAR) | Revised Price (QAR)\n"
        "SKU-CP-22 | Copper Pipe 22mm Type-L | 145.00 | 138.00\n"
        "SKU-STL-16 | Deformed Steel Rebar 16mm | 2450.00 | 2390.00\n"
        "SKU-CBL-4C | Armored Power Cable 4-Core | 34.00 | 31.50\n"
        "SKU-VAL-50 | Brass Gate Valve 2-inch | 88.00 | 82.00\n"
        "SKU-TILE-01 | Ceramic Floor Tile Box | 100.00 | 100.00\n"
        "SKU-PVC-110 | UPVC Drainage Pipe 110mm | 42.50 | 42.50\n"
        "SKU-CEM-50 | Portland Cement 50kg Bag | 14.00 | 14.00\n"
        "SKU-PLT-01 | Standard Euro Pallet | 55.00 | 55.00\n"
    )
    with open(os.path.join(KB_DIR, "supplier_price_memo.txt"), "w", encoding="utf-8") as f:
        f.write(memo_content)

    for fname in ("supplier_prices.txt", "procurement_policy.txt"):
        src = os.path.join(BASE_DIR, "data", fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(KB_DIR, fname))


def main() -> None:
    for d in (DOCS_DIR, AUDIO_DIR, FOLLOWUP_DIR, KB_DIR, GT_DIR):
        os.makedirs(d, exist_ok=True)

    write_knowledge_base()

    ground_truth_records = []
    csv_rows = []

    for sc in SCENARIOS:
        doc_id = sc["doc_id"]
        img_path = os.path.join(DOCS_DIR, f"{doc_id}.jpg")
        wav_path = os.path.join(AUDIO_DIR, f"{doc_id}_voice.wav")
        txt_path = os.path.join(FOLLOWUP_DIR, f"{doc_id}.txt")

        render_delivery_note_jpg(sc, img_path)
        synthesize_voice_wav(sc["voice_script"], wav_path, noise_level=sc["noise_level"])
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(sc["follow_up_text"])

        ground_truth_records.append({
            "doc_id": doc_id,
            "scenario": sc["scenario"],
            "expected_behavior": sc["expected_behavior"],
            "image_file": f"documents/delivery_note_images/{doc_id}.jpg",
            "audio_file": f"audio/{doc_id}_voice.wav",
            "follow_up_file": f"follow_up_messages/{doc_id}.txt",
            "voice_script": sc["voice_script"],
            "follow_up_text": sc["follow_up_text"],
            "items": sc["items"],
            "expected_status": sc["expected_status"],
            "expected_auto_approved": sc["expected_auto_approved"],
            "expected_flagged": sc["expected_flagged"],
            "expected_row_outcomes": sc["expected_row_outcomes"],
        })
        csv_rows.append([
            doc_id,
            sc["scenario"],
            sc["expected_behavior"],
            len(sc["items"]),
            sc["expected_auto_approved"],
            sc["expected_flagged"],
            sc["expected_status"],
        ])

    with open(os.path.join(GT_DIR, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(ground_truth_records, f, indent=2)

    with open(os.path.join(GT_DIR, "scenario_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "scenario", "expected_behavior", "total_rows", "expected_auto_approved", "expected_flagged", "expected_status"])
        writer.writerows(csv_rows)

    print(f"Generated {len(SCENARIOS)} scenarios in {DATASET_DIR}")


if __name__ == "__main__":
    main()
