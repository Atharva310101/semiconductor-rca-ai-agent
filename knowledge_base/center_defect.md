# BKM for Center Defects

**Description:**
A "Center" defect pattern is characterized by a cluster of failing dies located in the central region of the wafer.

**Common Root Causes:**
1.  **Deposition Non-Uniformity:** Issues with the gas flow during the chemical vapor deposition (CVD) process can lead to the deposited film being too thick or too thin in the center. This is often the primary cause. Check the `flow_rate_psi` parameter in the manufacturing logs for anomalies or high variance.
2.  **Center Temperature Variation:** If the wafer chuck does not maintain a uniform temperature, the center may be hotter or cooler than the edges, affecting reaction rates.
3.  **Mechanical Stress:** Incorrect pressure from a central probe during testing can sometimes induce stress and cause failures.