"""count-my-baseball (cmb): training-free counting of hundreds of small objects.

  cmb.locate     - DINOv3 dense features, seed map, area and scale (Locate); persistence peaks;
                   GroundingDINO area for the LVLM-Count-style baseline
  cmb.partition  - ownership cells sized by the scale, and the query image of one cell
  cmb.count      - seed naming and exemplars, cell queries, the reliable range K, counting passes,
                   propose -> verify rules, the procedural scenes and the choice of the rule
  cmb.data       - procedural synthetic cells and whole scenes with exact ground truth
  cmb.mllm       - direct questions, the shared Claude client (cost ledger), strict parsing
  cmb.runlog     - run directories, provenance, cost summary, budget guard
"""

__version__ = "1.0.0"
