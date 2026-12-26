# Golden set

50 receipts from the CORD v2 validation split (7f0115a4b758a71d6473b8d085751692da2fef98), drawn with
`random.Random(0).sample(sorted(validation ids), 50)` (rvlm.eval.golden.select_ids).
`labels.jsonl` holds their labels in the project's canonical form.

CORD v2 is released by Clova AI under CC BY 4.0: https://github.com/clovaai/cord
(Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", 2019).
The labels here are converted (canonical field order, list fixes; see rvlm.data.schema).
