# BKM for Scratch Defects

**Description:**
A "Scratch" defect is a linear or curvilinear pattern of failing dies, indicating physical damage to the wafer surface at some point during the manufacturing process.

**Common Root Causes:**
1.  **Mechanical Abrasion:** The most direct cause is a piece of equipment (e.g., a handler, a probe tip) physically scratching the wafer. This can cause severe electrical leakage. The `leakage_current_ua` test is highly sensitive to this type of damage and will often show widespread failures along the scratch path.
2.  **Particle Contamination:** A hard particle dragged across the wafer surface during polishing (CMP) or cleaning can also create a scratch.
3.  **Post-Fab Handling:** Damage can occur after the main fabrication process, during transport or preparation for dicing.