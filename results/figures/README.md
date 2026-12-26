# Figures

Made by `python scripts/make_figures.py` from the committed results; every number is read from results/. Case-study photos and labels: CORD v2 (Clova AI, CC BY 4.0).

## fig1_baselines.png

![fig1_baselines.png](fig1_baselines.png)

Field-level F1 on the CORD v2 test set (100 receipts). Fine-tuning Qwen3-VL-2B with QLoRA on 800 receipts lifts F1 by 41.2 points over the same model zero-shot (95% interval 37.8 to 44.4) and by 15.1 points over Qwen3-VL-4B zero-shot; feeding the 2B model OCR text instead of the image does worse than the image alone. Mean of 3 seeds, range 0.852 to 0.876.

## fig2_resolution.png

![fig2_resolution.png](fig2_resolution.png)

F1 of the fine-tuned model (seed 1) on CORD test as images shrink from R1 (1086 visual tokens on average) to R5 (245). F1 is flat from R1 to R3; the served level, R4 (388 tokens), costs 4.1 points, more than the 2-point bar set before the test run, so claim 3 is inconclusive. R4 was chosen on validation, where it lost 1.3 points.

## fig3_formats.png

![fig3_formats.png](fig3_formats.png)

JSON against TOON as the output format, CORD test. Zero-shot, TOON scores higher (0.52 against 0.45) but 35% of its outputs do not parse, and zero-shot JSON is long mainly because the model fills unprinted fields with placeholder zeros. Fine-tuned on the same labels, the TOON model writes slightly more tokens than the JSON model (120 against 118) and scores 4.3 points lower: claim 2b is falsified.

## fig4_review.png

![fig4_review.png](fig4_review.png)

The validation layer on the served model's 100 CORD test receipts. 28 are sent to review, 1 of them in fact right (precision 0.96); of the 61 receipts with any wrong field, the checks catch 27 (recall 0.44). The checks test sums and formats, so a missed or invented field that breaks no sum passes.

## fig5_load.png

![fig5_load.png](fig5_load.png)

Load test of the deployed API (vLLM on one Modal T4, closed loop, 100 s per scenario after a 20 s warm-up). Throughput grows from 0.21 receipts/s with one request in flight to 2.40 with 32, while median latency rises from 4.1 s to 11.2 s; GPU cost per 1,000 receipts falls from $0.71 to $0.06. The TOON adapter is slower at every level.

## fig6_data.png

![fig6_data.png](fig6_data.png)

F1 on CORD validation for the same training recipe on nested subsets of the training set: 0.685 with 100 receipts, 0.848 with 400, 0.895 with all 800. The curve has not flattened, so more labelled receipts would likely help.

## case1_clean.png

![case1_clean.png](case1_clean.png)

A test receipt (cord_test_0075) the served model extracts exactly; every check passes and it is accepted without review.

## case2_toon_win.png

![case2_toon_win.png](case2_toon_win.png)

One of 3 test receipts (cord_test_0005) the TOON model gets exactly right and the JSON model of the same seed does not; the opposite happens on 11.

## case3_flagged_total.png

![case3_flagged_total.png](case3_flagged_total.png)

A wrong extraction (cord_test_0070, F1 0.56) the sum checks send to review: the items no longer add up to the subtotal.

## case4_missed_error.png

![case4_missed_error.png](case4_missed_error.png)

The served model's lowest-scoring receipt among those accepted automatically (cord_test_0099, F1 0.15): its errors break no sum, so no check fires. This is the failure mode behind the low recall in Figure 4.
