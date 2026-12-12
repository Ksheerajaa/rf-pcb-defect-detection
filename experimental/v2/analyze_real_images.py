# --- repo bootstrap: find the repo root, make src/ importable, run from the root ---
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.isdir(_os.path.join(_ROOT, "src")): _ROOT = _os.path.dirname(_ROOT)
for _d in ("data_prep", "src"): _sys.path.insert(0, _os.path.join(_ROOT, _d))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------
import os
import glob
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = _ROOT
RF_TEST_DIR = os.path.join(ROOT, "RF_Test")
OUT_DIR = os.path.join(ROOT, "results_v2")
os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)

# Visual analysis notes for each board
ANALYSIS_DATA = {
    "RF1": {
        "type": "Bare microstrip substrate",
        "surface": "Blue-grey substrate with linear copper traces and ground planes on a wooden desk. No components or solder joints.",
        "defects": "None visibly present. Completely clean board.",
        "triage": "bare",
        "trace": "Yes (linear copper traces present)"
    },
    "RF2": {
        "type": "Cavity filter array module",
        "surface": "Four circular metallic cavity filter blocks on a blue base. Real solder joints at the center pins.",
        "defects": "Solder joints at center pins are present (4 labeled boxes in GT).",
        "triage": "mixed",
        "trace": "No (no linear etched traces, only circular cavities and pins)"
    },
    "RF3": {
        "type": "SMA microstrip filter",
        "surface": "Grey/blue substrate with linear microstrip traces and SMA connectors on both ends. Soldered SMA pins.",
        "defects": "SMA connector pin solder joints are present.",
        "triage": "bare",
        "trace": "Yes (linear microstrip traces present)"
    },
    "RF4": {
        "type": "Populated RF amplifier module",
        "surface": "Amplifier circuit in a milled metal carrier. Populated with chip components, inductors, transistors, and connectors. Heavily hand-soldered.",
        "defects": "Excess solder blobs/flooded ground planes, solder joints present (4 labeled boxes in GT).",
        "triage": "soldered",
        "trace": "Yes (amplifier microstrip traces present)"
    },
    "RF5": {
        "type": "Populated RF amplifier module",
        "surface": "Populated amplifier circuit in a metal housing. Chip components, IC, transistors, and SMA connectors. Heavily hand-soldered.",
        "defects": "Hand-soldered joints around components (3 labeled boxes in GT).",
        "triage": "soldered",
        "trace": "Yes (microstrip traces present)"
    },
    "RF6": {
        "type": "Populated RF amplifier module",
        "surface": "Populated amplifier circuit in a metal housing. IC, resistors, capacitors, inductors. Heavily hand-soldered with visible flux residues.",
        "defects": "Hand-soldered joints, excess solder on pads (3 labeled boxes in GT).",
        "triage": "soldered",
        "trace": "Yes (microstrip traces present)"
    },
    "RF7": {
        "type": "Populated RF amplifier module",
        "surface": "Populated amplifier circuit in a metal housing. Components hand-soldered, with a red jumper wire soldered across the board.",
        "defects": "Hand-soldered joints and jumper wire connection (4 labeled boxes in GT).",
        "triage": "soldered",
        "trace": "Yes (microstrip traces present)"
    },
    "RF8": {
        "type": "Populated RF module",
        "surface": "Yellow substrate populated with components, SMA connectors, and pins. Hand-soldered joints.",
        "defects": "Hand-soldered component and SMA connections (3 labeled boxes in GT).",
        "triage": "soldered",
        "trace": "Yes (microstrip traces present)"
    },
    "RF9": {
        "type": "Populated RF amplifier module",
        "surface": "Amplifier module with chip components, inductors, and connectors in a metal frame. Hand-soldered joints.",
        "defects": "Hand-soldered joints (3 labeled boxes in GT).",
        "triage": "soldered",
        "trace": "Yes (microstrip traces present)"
    },
    "RF10": {
        "type": "Bare milled substrate",
        "surface": "Grey/brown substrate with milled linear copper traces. No components or solder joints.",
        "defects": "None visibly present.",
        "triage": "bare",
        "trace": "Yes (linear copper traces present)"
    },
    "RF11": {
        "type": "Bare patch antenna array",
        "surface": "Orange/brown substrate with rectangular copper patch elements arranged in a grid. No components or solder.",
        "defects": "None visibly present.",
        "triage": "bare",
        "trace": "Yes (rectangular copper patches form traces/edges)"
    },
    "RF12": {
        "type": "Yellow patch array / divider board",
        "surface": "Yellow substrate with square/rectangular metallic pads, divider traces, and SMA connectors at the edge. Identical to RF13.",
        "defects": "SMA connector pins are soldered at the board edge.",
        "triage": "mixed",
        "trace": "Yes (linear/patch copper traces present)"
    },
    "RF13": {
        "type": "Yellow patch array / divider board",
        "surface": "Yellow substrate with square/rectangular metallic pads, divider traces, and SMA connectors at the edge. Identical to RF12.",
        "defects": "SMA connector pins are soldered at the board edge.",
        "triage": "mixed",
        "trace": "Yes (linear/patch copper traces present)"
    },
    "RF14": {
        "type": "Workbench overview with multiple boards",
        "surface": "Wide shot of a workbench containing several small populated boards, SMA modules, cables, and patch antenna arrays.",
        "defects": "Multiple small boards show soldered components and SMA connectors.",
        "triage": "mixed",
        "trace": "Yes (traces on various boards are visible)"
    },
    "RF15": {
        "type": "Milled brass stripline housing",
        "surface": "Milled brass enclosure containing striplines. Two SMA connector pins soldered to the internal copper lines. No other components.",
        "defects": "SMA pin solder joints are present (2 labeled boxes in GT).",
        "triage": "bare",
        "trace": "No (stripline is deep in housing, brass walls are dominant. We exclude trace crack / copper short bridge to avoid placing defects on brass walls)"
    }
}

def main():
    images = sorted(glob.glob(os.path.join(RF_TEST_DIR, "*.jpeg")))
    
    # Write real_image_analysis.md
    md_path = os.path.join(OUT_DIR, "real_image_analysis.md")
    with open(md_path, "w") as f:
        f.write("# Real Image Analysis (RF_Test)\n\n")
        f.write("This document summarizes the visual triage and surface conditions of the 15 real RF test boards in `RF_Test/`.\n\n")
        f.write("## Board Triage and Trace Eligibility Table\n\n")
        f.write("| Board ID | Image Size | Board Type / Description | Visible Surface Condition | Present Defect Classes | BOARD_TRIAGE | TRACE_ELIGIBLE |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        
        for img_path in images:
            name = os.path.splitext(os.path.basename(img_path))[0]
            im = Image.open(img_path)
            w, h = im.size
            data = ANALYSIS_DATA[name]
            f.write(f"| {name} | {w}x{h} | {data['type']} | {data['surface']} | {data['defects']} | `{data['triage']}` | `{'Yes' if data['trace'] == 'Yes' else 'No'}` |\n")
            
        f.write("\n## Discrepancies and Triage Corrections\n\n")
        f.write("1. **RF12 and RF13 Alignment**: RF12 and RF13 are identical yellow patch array / divider boards. In the original `defect_render_v2.py`, RF12 was triaged as `bare` and excluded from `TRACE_ELIGIBLE`, while RF13 was triaged as `mixed` and included in `TRACE_ELIGIBLE`. We corrected this by aligning RF12 to match RF13, setting its triage to `mixed` and adding it to `TRACE_ELIGIBLE`.\n")
        f.write("2. **RF15 Triage Reasoning**: RF15 is a milled brass housing with two SMA joints. It contains real hand-solder joints on SMA connectors. However, to prevent the renderer from placing solder defects on the brass walls of the housing (which would look physically implausible), we retain its `bare` triage status. This correctly limits it to non-solder classes (oxidation/corrosion).\n")
        
    print(f"Saved report to {md_path}")

    # Re-generate the montage to ensure it's up to date
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    axes = axes.ravel()
    for i, img_path in enumerate(images):
        name = os.path.splitext(os.path.basename(img_path))[0]
        im = Image.open(img_path)
        axes[i].imshow(im)
        axes[i].set_title(f"{name} ({im.width}x{im.height})", fontsize=12)
        axes[i].axis("off")
    plt.tight_layout()
    montage_path = os.path.join(OUT_DIR, "figures", "real_boards_montage.png")
    plt.savefig(montage_path, dpi=100)
    print(f"Saved montage to {montage_path}")

if __name__ == "__main__":
    main()
