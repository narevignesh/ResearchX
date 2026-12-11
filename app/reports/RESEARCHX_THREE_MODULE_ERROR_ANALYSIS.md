# ResearchX Three-Module Error Analysis

- **Generated At:** `2026-12-11 21:46:23` | **Mode:** `live_three_module_run`

## 1. RAG Question Answering Error Breakdown
- **Citation Error Types:** `{"wrong_or_missing_paper": 0, "invalid_page_or_identity": 0, "unsupported_statement": 2}`
- **Faithfulness Summary:** `94/105` supported, `1` contradicted, `10` unsupported.

- `RQA_012` (`1604.03169v2`): Faithfulness=`0.7500` | Flagged: No temperature metrics are mentioned in the provided excerpts.
- `RQA_044` (`1906.09020v2`): Faithfulness=`0.6667` | Flagged: The paper focuses on image classification, not treatment details.
- `RQA_052` (`2403.05379v2`): Faithfulness=`0.7143` | Flagged: The evaluation metrics and results discussed in the excerpts relate to classification performance and interpretability, not clinical survival outcomes.
- `RQA_068` (`2504.02602v2`): Faithfulness=`0.8333` | Flagged: The reported metrics are computer vision performance indicators (e.g., mAP@50−95, F1 Score), not biological assay values like PCR cycle thresholds.
- `RQA_076` (`2506.05167v2`): Faithfulness=`0.6667` | Flagged: No such metric is mentioned in the provided excerpts.
- `RQA_084` (`2508.05666v1`): Faithfulness=`0.5000` | Flagged: Relevant context spans Abstract, Results.
- `RQA_020` (`2508.10817v1`): Faithfulness=`0.6667` | Flagged: No excerpt mentions fertilizer or dosage schedules.
- `RQA_036` (`2509.12274v1`): Faithfulness=`0.5000` | Flagged: Relevant context spans Conclusion.
- `RQA_092` (`2510.26012v3`): Faithfulness=`0.6667` | Flagged: The provided paper does not contain information regarding a 'human-likeness Turing test score' or any evaluation by 'IEEE editors.' The excerpts indicate that AutoSurvey2 generates output with 'publication-ready IEEE styling' (Page 9) and is evaluated on dimensions of Coverage, Structure, and Relevance, achieving an average score of 4.76 (Page 10).

## 2. Scientific Paper Summarization Error Breakdown (Focus on Weakest Studies)
- **Aggregate Taxonomy:** `{"partial_evidence_alignment": 20, "missing_or_mismatched_number": 1, "unsupported_future_work": 1, "unsupported_claim": 3}`

### `1604.03169v2` (Factual Accuracy = `0.9143`)
- [executive_summary] (`partially_correct` / `partial_evidence_alignment`): However, evaluating the model on a small, independent online-sourced dataset of 121 images reveals a drop in accuracy to 31.40%, demonstrati (missing_nums=[])
- [models_and_algorithms] (`partially_correct` / `partial_evidence_alignment`): Consistently outperformed AlexNet across experimental configurations, achieving peak controlled accuracy of 99.35%. (missing_nums=[])
- [limitations.evidence_supported] (`partially_correct` / `partial_evidence_alignment`): Interpretation: Controlled data collection protocols introduce inherent background homogeneity and potential dataset bias that limits immedi (missing_nums=[])
### `2508.10817v1` (Factual Accuracy = `0.9333`)
- [research_background] (`partially_correct` / `partial_evidence_alignment`): This gap motivates a lightweight, deployable solution. (missing_nums=[])
- [models_and_algorithms] (`partially_correct` / `partial_evidence_alignment`): EfficientNet-B1 Scaled EfficientNet Higher accuracy with modest increase in parameters (missing_nums=[])
### `2508.08317v1` (Factual Accuracy = `0.9762`)
- [experimental_setup] (`partially_correct` / `partial_evidence_alignment`): It synthesizes results from cited studies, which vary in train/test splits, image dimensions, and hardware. (missing_nums=[])
### `2601.17290v1` (Factual Accuracy = `0.9796`)
- [experimental_setup] (`partially_correct` / `partial_evidence_alignment`): Models converged by epoch 30. (missing_nums=[])
### `2509.12274v1` (Factual Accuracy = `0.9500`)
- [key_contributions] (`partially_correct` / `partial_evidence_alignment`): Successfully benchmarked multiple deep learning architectures (VGG-19, InceptionResNetV2, InceptionV3) for identifying biotic and abiotic st (missing_nums=[])
- [future_research_directions] (`partially_correct` / `partial_evidence_alignment`): Expand real-time automated actuation based on deep learning disease diagnostics alongside environmental control [Page 1, Section: Abstract]. (missing_nums=[])
### `1906.09020v2` (Factual Accuracy = `0.8864`)
- [dataset_description] (`incorrect` / `missing_or_mismatched_number`): C‑NMC dataset: Contains white blood cell images from 154 subjects (84 ALL, 70 Normal). (missing_nums=['70'])
- [architecture_and_workflow] (`partially_correct` / `partial_evidence_alignment`): A linear classifier produces the final ALL/Normal prediction. (missing_nums=[])
- [key_contributions] (`partially_correct` / `partial_evidence_alignment`): Provides open‑source code for reproducibility at the cited GitHub repository. (missing_nums=[])
- [future_research_directions] (`unsupported` / `unsupported_future_work`): Assess model generalization on external datasets beyond the C‑NMC challenge. (missing_nums=[])
- [overall_conclusion] (`unsupported` / `unsupported_claim`): While the approach shows promise for resource‑limited settings, further work is needed to improve specificity and to validate the model on i (missing_nums=[])
### `2510.26012v3` (Factual Accuracy = `0.9643`)
- [limitations.evidence_supported] (`partially_correct` / `partial_evidence_alignment`): Interpretation: Automated dependency on external database availability (such as DBLP and arXiv APIs) may impact pipeline reproducibility if  (missing_nums=[])
### `2308.16688v1` (Factual Accuracy = `0.7674`)
- [research_objectives] (`partially_correct` / `partial_evidence_alignment`): 1) Build a zero‑shot LLM pipeline for article categorization. (missing_nums=[])
- [proposed_methodology] (`partially_correct` / `partial_evidence_alignment`): Evaluate on held‑out test split, reporting accuracy, precision, recall, and F1. (missing_nums=[])
- [models_and_algorithms] (`partially_correct` / `partial_evidence_alignment`): BART-large-cnn CNN‑augmented BART for better local context To capture fine‑grained title features (missing_nums=[])
- [experimental_setup] (`partially_correct` / `partial_evidence_alignment`): Held‑out test split (exact ratio not specified). (missing_nums=[])
- [architecture_and_workflow] (`partially_correct` / `partial_evidence_alignment`): Preprocess titles/abstracts → tokenization → prompt construction → BART inference → probability aggregation → label assignment. (missing_nums=[])

## 3. Multi-Paper Literature Review Attribution & Error Breakdown
- **Citation Error Types:** `{"wrong_or_missing_paper": 0, "invalid_page_or_identity": 0, "unsupported_statement": 2}`
- **Factual Claim Taxonomy:** `{"missing_or_mismatched_number": 1, "partial_evidence_alignment": 6, "unsupported_claim": 1}`

- `plant_disease_detection_5` (`2508.10817`): Unsupported citation claim: Kumar et al. (2025) utilized a unified dataset covering 101 classes across 33 crops, explicitly reporting that their dataset comprises 37% lab and 67%
- `automated_literature_synthesis_5` (`2505.14242`): Unsupported citation claim: [2505.14242v1] Gap: Missing train/validation/test splits prevents assessment of overfitting; systematic split reporting is required for reproducibilit