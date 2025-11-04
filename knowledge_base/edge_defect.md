# BKM for Edge Defects (Edge-Ring & Edge-Loc)

**Description:**
Edge defects, including "Edge-Ring" and "Edge-Loc" (localized edge), are identified by failing dies concentrated near the outer perimeter of the wafer.

**Common Root Causes:**
1.  **Etch Non-Uniformity:** The plasma etching process can be difficult to control at the wafer's edge, leading to over or under-etching. This is a very common cause. Check the `etch_uniformity` parameter in the test logs for high failure rates.
2.  **Wafer Handling Issues:** Robotic handlers that grip the wafer by its edge can cause micro-scratches or contamination, leading to localized failures.
3.  **Focus Ring Degradation:** The focus ring, a component of the etch chamber, can wear out over time, leading to instability in the plasma at the edge.