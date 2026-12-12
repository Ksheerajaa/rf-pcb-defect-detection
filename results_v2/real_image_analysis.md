# Real Image Analysis (RF_Test)

This document summarizes the visual triage and surface conditions of the 15 real RF test boards in `RF_Test/`.

## Board Triage and Trace Eligibility Table

| Board ID | Image Size | Board Type / Description | Visible Surface Condition | Present Defect Classes | BOARD_TRIAGE | TRACE_ELIGIBLE |
|---|---|---|---|---|---|---|
| RF1 | 1280x963 | Bare microstrip substrate | Blue-grey substrate with linear copper traces and ground planes on a wooden desk. No components or solder joints. | None visibly present. Completely clean board. | `bare` | `No` |
| RF10 | 1280x963 | Bare milled substrate | Grey/brown substrate with milled linear copper traces. No components or solder joints. | None visibly present. | `bare` | `No` |
| RF11 | 963x1280 | Bare patch antenna array | Orange/brown substrate with rectangular copper patch elements arranged in a grid. No components or solder. | None visibly present. | `bare` | `No` |
| RF12 | 1280x963 | Yellow patch array / divider board | Yellow substrate with square/rectangular metallic pads, divider traces, and SMA connectors at the edge. Identical to RF13. | SMA connector pins are soldered at the board edge. | `mixed` | `No` |
| RF13 | 1280x963 | Yellow patch array / divider board | Yellow substrate with square/rectangular metallic pads, divider traces, and SMA connectors at the edge. Identical to RF12. | SMA connector pins are soldered at the board edge. | `mixed` | `No` |
| RF14 | 1280x963 | Workbench overview with multiple boards | Wide shot of a workbench containing several small populated boards, SMA modules, cables, and patch antenna arrays. | Multiple small boards show soldered components and SMA connectors. | `mixed` | `No` |
| RF15 | 1280x963 | Milled brass stripline housing | Milled brass enclosure containing striplines. Two SMA connector pins soldered to the internal copper lines. No other components. | SMA pin solder joints are present (2 labeled boxes in GT). | `bare` | `No` |
| RF2 | 1280x963 | Cavity filter array module | Four circular metallic cavity filter blocks on a blue base. Real solder joints at the center pins. | Solder joints at center pins are present (4 labeled boxes in GT). | `mixed` | `No` |
| RF3 | 1280x963 | SMA microstrip filter | Grey/blue substrate with linear microstrip traces and SMA connectors on both ends. Soldered SMA pins. | SMA connector pin solder joints are present. | `bare` | `No` |
| RF4 | 1280x963 | Populated RF amplifier module | Amplifier circuit in a milled metal carrier. Populated with chip components, inductors, transistors, and connectors. Heavily hand-soldered. | Excess solder blobs/flooded ground planes, solder joints present (4 labeled boxes in GT). | `soldered` | `No` |
| RF5 | 1280x963 | Populated RF amplifier module | Populated amplifier circuit in a metal housing. Chip components, IC, transistors, and SMA connectors. Heavily hand-soldered. | Hand-soldered joints around components (3 labeled boxes in GT). | `soldered` | `No` |
| RF6 | 1280x963 | Populated RF amplifier module | Populated amplifier circuit in a metal housing. IC, resistors, capacitors, inductors. Heavily hand-soldered with visible flux residues. | Hand-soldered joints, excess solder on pads (3 labeled boxes in GT). | `soldered` | `No` |
| RF7 | 1280x963 | Populated RF amplifier module | Populated amplifier circuit in a metal housing. Components hand-soldered, with a red jumper wire soldered across the board. | Hand-soldered joints and jumper wire connection (4 labeled boxes in GT). | `soldered` | `No` |
| RF8 | 1280x963 | Populated RF module | Yellow substrate populated with components, SMA connectors, and pins. Hand-soldered joints. | Hand-soldered component and SMA connections (3 labeled boxes in GT). | `soldered` | `No` |
| RF9 | 963x1280 | Populated RF amplifier module | Amplifier module with chip components, inductors, and connectors in a metal frame. Hand-soldered joints. | Hand-soldered joints (3 labeled boxes in GT). | `soldered` | `No` |

## Discrepancies and Triage Corrections

1. **RF12 and RF13 Alignment**: RF12 and RF13 are identical yellow patch array / divider boards. In the original `defect_render_v2.py`, RF12 was triaged as `bare` and excluded from `TRACE_ELIGIBLE`, while RF13 was triaged as `mixed` and included in `TRACE_ELIGIBLE`. We corrected this by aligning RF12 to match RF13, setting its triage to `mixed` and adding it to `TRACE_ELIGIBLE`.
2. **RF15 Triage Reasoning**: RF15 is a milled brass housing with two SMA joints. It contains real hand-solder joints on SMA connectors. However, to prevent the renderer from placing solder defects on the brass walls of the housing (which would look physically implausible), we retain its `bare` triage status. This correctly limits it to non-solder classes (oxidation/corrosion).
