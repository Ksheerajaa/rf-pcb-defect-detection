# RF-PCB Defect Taxonomy (v2)

This document outlines the v2 taxonomy of 8 RF-specific defect classes, defining their physical causes, microwave-frequency electrical consequences, visual signatures, verification references within the 15 `RF_Test` boards, and relevant engineering literature citations.

---

### 1. Excess Solder Blob
* **Physical Cause:** Excessive solder wire feed, incorrect soldering iron tip size, or inadequate temperature profiling during manual soldering.
* **RF/Electrical Consequence:** An excess solder mass creates a local capacitive discontinuity. At microwave frequencies, this increases the shunt capacitance ($C_p$) to the ground plane, shifting the characteristic impedance ($Z_0 = \sqrt{L/C}$) downward, inducing impedance mismatches, high voltage standing wave ratio (VSWR), and signal reflections.
* **Visual Signature:** A rounded, shiny metallic blob with smooth contours, high-contrast specular highlights (white spots), and metallic mottling (grainy silver texture) blending smoothly with the pad or lead via a soft, blurred edge.
* **Verified Against:** `RF4`, `RF5`, `RF6`, `RF7`, `RF8`, `RF9` (all hand-soldered boards).
* **RF Reasoning Source:** Pozar, D. M., *Microwave Engineering* (Chapter 5 on Microstrip Discontinuities) — geometric protrusions act as parasitic shunt capacitors.

### 2. Solder Bridge
* **Physical Cause:** Solder crossing the gap between adjacent microstrip lines or SMT pads, typically caused by excess solder volume, lack of solder mask, or solder mask misalignment.
* **RF/Electrical Consequence:** Creates a direct electrical short circuit. In RF/microwave components like couplers or power dividers, this completely destroys port-to-port isolation and causes severe signal reflections, signal leakage, and crosstalk.
* **Visual Signature:** An elongated metallic bridge (often dumbbell-shaped) connecting two distinct copper traces or pads, featuring realistic metallic mottling and a shiny specular highlight across the bridge body.
* **Verified Against:** `RF6`, `RF7`.
* **RF Reasoning Source:** Bahl, I., *Lumped Elements for RF and Microwave Circuits* — parasitic coupling and physical shorts in microstrip networks degrade isolation metrics.

### 3. Solder Splatter
* **Physical Cause:** Volatilization of flux or moisture within the solder during rapid heating or manual rework, causing tiny molten solder particles to be ejected from the joint.
* **RF/Electrical Consequence:** Small stray solder particles landing near microstrip lines introduce parasitic capacitance and scattering sites, leading to localized return loss and potential dielectric breakdown under high-power RF transmission.
* **Visual Signature:** A cluster of small, scattered grey dots or bright specular highlights situated in the vicinity of a solder joint on the bare substrate.
* **Verified Against:** `RF14` ( workbench overview containing splattered solder fragments).
* **RF Reasoning Source:** IPC-A-610G, *Acceptability of Electronic Assemblies* (Section 5.2.7) — solder splatters represent a significant reliability and high-frequency electrical clearance hazard.

### 4. Insufficient Solder
* **Physical Cause:** Under-feeding of solder, poor thermal transfer to the joint (insufficient dwell time), or incorrect pad geometry leading to solder starvation.
* **RF/Electrical Consequence:** Leads to high series resistance, high insertion loss ($S_{21}$ attenuation), and potential mechanical joint failure. At RF, a starved fillet increases contact inductance ($L_s$), which degrades phase response and adds high-frequency impedance mismatch.
* **Visual Signature:** A thin, starved fillet covering less of the pad/component lead, characterized by a dull, matte grey appearance with visible dark craters (voids) and no specular highlights.
* **Verified Against:** `RF4`, `RF5`, `RF6`.
* **RF Reasoning Source:** IPC-A-610G (Section 8.3 on SMT Fillets) and standard SMT parasitic modeling — starved joints increase series contact inductance.

### 5. Cold Solder Joint
* **Physical Cause:** Insufficient heat application, disturbance of the components during solder solidification, or surface contamination of the pads/leads.
* **RF/Electrical Consequence:** High, non-linear contact resistance. When subjected to RF signals, cold joints create thermal hotspots (high insertion loss) and introduce Passive Intermodulation (PIM) distortion, generating harmonic interference.
* **Visual Signature:** An irregular, frosty, rough-textured grey joint with NO specular highlight (indicating a crystallized, non-reflective surface).
* **Verified Against:** `RF5`, `RF6`, `RF7`, `RF8`.
* **RF Reasoning Source:** Hiebel, M., *Fundamentals of Real-Time Active and Passive Intermodulation Measurements* — non-linear metal-oxide boundaries at poor solder joints are primary sources of PIM.

### 6. Oxidation / Corrosion
* **Physical Cause:** Moisture, atmospheric oxygen, or corrosive chemical residues (like uncleaned activated rosin flux) reacting with bare copper or brass surfaces.
* **RF/Electrical Consequence:** Oxidation dramatically increases surface resistivity ($\rho_s$). Due to the skin effect, RF currents at microwave frequencies flow entirely in the outer skin depth ($\delta = \sqrt{2/\omega \mu \sigma}$). Oxides restrict this flow, causing severe signal attenuation and increased attenuation per unit length.
* **Visual Signature:** A semi-transparent tarnish patch of dark green (copper carbonate) or brownish-red (copper oxide) color that follows the underlying metallic texture, showing variable opacity depending on surface shine.
* **Verified Against:** `RF4`, `RF5`, `RF6`, `RF7` (observed on the brass housing frames and ground planes).
* **RF Reasoning Source:** Pozar, D. M., *Microwave Engineering* (Chapter 2 on Transmission Line Loss) — skin depth attenuation is directly proportional to surface resistivity and roughness.

### 7. Trace Crack / Open
* **Physical Cause:** Mechanical stress (bending, vibration) or thermal expansion mismatch between the metal trace and the PCB substrate.
* **RF/Electrical Consequence:** Creates a series open circuit. At RF, even a sub-micron crack blocks DC and acts as a tiny series gap capacitor, resulting in total signal reflection ($S_{11} \approx 0\text{ dB}$, high return loss) and blocking signal propagation.
* **Visual Signature:** A clean hairline gap cutting across a detected trace component, filled with the local substrate color, and flanked by thin dark lines representing the shadows of the copper edges.
* **Verified Against:** `RF4`, `RF5`, `RF6`, `RF7`, `RF8`, `RF9` (observed as cracks/damage near connectors and trace junctions).
* **RF Reasoning Source:** Pozar, D. M., *Microwave Engineering* (Chapter 5) — series gaps in microstrip lines are modeled as coupling series capacitors.

### 8. Copper Short Bridge
* **Physical Cause:** Under-etching or lithography errors leaving residual copper between adjacent traces or ground planes.
* **RF/Electrical Consequence:** Shunts the signal to the ground plane or adjacent channel, causing total signal loss, impedance mismatch, and severe leakage.
* **Visual Signature:** A thin bridge of copper-colored material matching the local copper trace color exactly (i.e. no grey solder or solder flux residues), connecting two nearby traces.
* **Verified Against:** `RF1`, `RF3`, `RF10`, `RF11`, `RF12`, `RF13`.
* **RF Reasoning Source:** IPC-6012E, *Qualification and Performance Specification for Rigid Printed Boards* — conductor spacing violations and under-etching degrade isolation and impedance control.
