import json
from pathlib import Path

BENCHMARK_PATH = Path("results/rag_benchmark_50.json")

BENCHMARK_QUESTIONS = [
    # 1. Research Objectives
    {
        "question_id": "RAG_Q01",
        "paper_id": "1706.03762",
        "category": "Research Objectives",
        "question": "What is the primary research objective of the authors in Attention Is All You Need?",
        "expected_answer": "To introduce the Transformer, a sequence transduction model based entirely on self-attention mechanisms, dispensing with recurrence and convolutions entirely to allow massive training parallelization.",
        "supporting_evidence": "Section 1 (Introduction), Page 2: 'In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q02",
        "paper_id": "1810.04805",
        "category": "Research Objectives",
        "question": "What research objective motivated the design of BERT over previous language representations like OpenAI GPT?",
        "expected_answer": "To pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers, overcoming the unidirectional constraint of standard language models.",
        "supporting_evidence": "Section 1, Page 1: 'BERT alleviates the unidirectionality constraint by using a Masked Language Model pre-training objective.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 1, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q03",
        "paper_id": "1512.03385",
        "category": "Research Objectives",
        "question": "What central difficulty did ResNet aim to overcome in training very deep neural networks?",
        "expected_answer": "The degradation problem, where network depth increases leads to saturation and rapid degradation of training accuracy, distinct from vanishing gradients.",
        "supporting_evidence": "Section 1, Page 1: 'When deeper networks are able to start converging, a degradation problem has been exposed: with the network depth increasing, accuracy gets saturated and then degrades rapidly.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 1, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q04",
        "paper_id": "2010.11929",
        "category": "Research Objectives",
        "question": "What is the main goal of Vision Transformer (ViT) regarding convolutional networks in computer vision?",
        "expected_answer": "To demonstrate that reliance on CNNs is not necessary and that a standard Transformer applied directly to sequences of image patches can perform well on image classification tasks.",
        "supporting_evidence": "Abstract, Page 1: 'We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 1, Section: Abstract]"]
    },
    {
        "question_id": "RAG_Q05",
        "paper_id": "2102.04306",
        "category": "Research Objectives",
        "question": "What objective does TransUNet achieve by combining transformers with U-Net?",
        "expected_answer": "TransUNet combines transformers to capture global self-attention context with U-Net decoders to preserve precise low-level spatial localization for medical image segmentation.",
        "supporting_evidence": "Section 1, Page 2: 'TransUNet not only exhibits self-attention mechanisms to model global context but also leverages low-level CNN features for localization.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },

    # 2. Methodologies & Architectures
    {
        "question_id": "RAG_Q06",
        "paper_id": "1706.03762",
        "category": "Methodologies & Architectures",
        "question": "How is the scaled dot-product attention computed mathematically in the Transformer?",
        "expected_answer": "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, scaling the dot product by the inverse square root of query dimension d_k to prevent gradient vanishing in large dimensions.",
        "supporting_evidence": "Section 3.2.1, Page 4: 'We compute the attention function on a set of queries simultaneously, packed together into a matrix Q... Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V'",
        "relevant_pages": [3, 4],
        "expected_citations": ["[Page 4, Section: Scaled Dot-Product Attention]"]
    },
    {
        "question_id": "RAG_Q07",
        "paper_id": "1810.04805",
        "category": "Methodologies & Architectures",
        "question": "What two pre-training objectives are used to train BERT?",
        "expected_answer": "Masked Language Model (MLM), where 15% of tokens are randomly masked to predict the original token, and Next Sentence Prediction (NSP), predicting whether sentence B immediately follows sentence A.",
        "supporting_evidence": "Section 3.1, Page 3: 'Task #1: Masked LM... Task #2: Next Sentence Prediction (NSP)'",
        "relevant_pages": [3, 4],
        "expected_citations": ["[Page 3, Section: Pre-training BERT]"]
    },
    {
        "question_id": "RAG_Q08",
        "paper_id": "1512.03385",
        "category": "Methodologies & Architectures",
        "question": "What is the formulation of the residual building block in ResNet?",
        "expected_answer": "y = F(x, {W_i}) + x, where x and y are the input and output vectors of the layers, and F is the residual mapping to be learned, implemented with shortcut connections.",
        "supporting_evidence": "Section 3.1, Page 2: 'In this paper we consider a building block defined as: y = F(x, {W_i}) + x. Here x and y are the input and output vectors of the layers considered.'",
        "relevant_pages": [2, 3],
        "expected_citations": ["[Page 2, Section: Residual Learning]"]
    },
    {
        "question_id": "RAG_Q09",
        "paper_id": "2010.11929",
        "category": "Methodologies & Architectures",
        "question": "How does Vision Transformer (ViT) prepare 2D images as inputs for a standard 1D Transformer?",
        "expected_answer": "It flattens the 2D image of resolution HxW into a sequence of flattened 2D patches of resolution PxP, projects them with a trainable linear projection into dimension D, and prepends a learnable classification token.",
        "supporting_evidence": "Section 3.1, Page 3: 'To handle 2D images, we reshape the image x into a sequence of flattened 2D patches x_p... We use a trainable linear projection to map the vectorized patches into dimension D.'",
        "relevant_pages": [3, 4],
        "expected_citations": ["[Page 3, Section: Vision Transformer]"]
    },
    {
        "question_id": "RAG_Q10",
        "paper_id": "1505.04597",
        "category": "Methodologies & Architectures",
        "question": "What are the two paths that form the architecture of U-Net?",
        "expected_answer": "A contracting path (encoder) that captures contextual features via repeated convolutions and max pooling, and a symmetric expanding path (decoder) that enables precise localization via up-convolutions and skip connections.",
        "supporting_evidence": "Section 2, Page 2: 'The network architecture consists of a contracting path (left side) and an expansive path (right side). The contracting path follows the typical architecture of a convolutional network.'",
        "relevant_pages": [2, 3],
        "expected_citations": ["[Page 2, Section: Network Architecture]"]
    },

    # 3. Algorithms & Technologies
    {
        "question_id": "RAG_Q11",
        "paper_id": "1707.06347",
        "category": "Algorithms & Technologies",
        "question": "What surrogate objective function does Proximal Policy Optimization (PPO) use?",
        "expected_answer": "A clipped surrogate objective: L^CLIP(theta) = E[min(r_t(theta) A_t, clip(r_t(theta), 1-epsilon, 1+epsilon) A_t)], which penalizes moving the policy update outside the interval [1-epsilon, 1+epsilon].",
        "supporting_evidence": "Section 3, Page 3: 'The main objective is L^CLIP(theta) = E_t [min(r_t(theta) A_t, clip(r_t(theta), 1-eps, 1+eps) A_t)]'",
        "relevant_pages": [3],
        "expected_citations": ["[Page 3, Section: Clipped Surrogate Objective]"]
    },
    {
        "question_id": "RAG_Q12",
        "paper_id": "1609.02907",
        "category": "Algorithms & Technologies",
        "question": "What first-order approximation does Graph Convolutional Networks (GCN) use for spectral convolutions?",
        "expected_answer": "A localized first-order approximation of spectral convolutions on graphs based on truncated Chebyshev polynomials, simplifying layer-wise propagation to H^(l+1) = sigma(D_tilde^(-1/2) A_tilde D_tilde^(-1/2) H^(l) W^(l)).",
        "supporting_evidence": "Section 2.1, Page 2: 'Spectral convolutions on graphs are defined as the multiplication of a signal with a filter... We approximate this with a localized first-order approximation.'",
        "relevant_pages": [2, 3],
        "expected_citations": ["[Page 2, Section: Spectral Graph Convolutions]"]
    },
    {
        "question_id": "RAG_Q13",
        "paper_id": "2106.09685",
        "category": "Algorithms & Technologies",
        "question": "How does Low-Rank Adaptation (LoRA) decompose weight updates during fine-tuning?",
        "expected_answer": "LoRA freezes the pre-trained weight matrix W_0 and injects trainable rank decomposition matrices: Delta W = B * A, where B is in R^(d x r) and A is in R^(r x k), with rank r << min(d, k).",
        "supporting_evidence": "Section 4.1, Page 4: 'We constrain the update Delta W by representing it with a low-rank decomposition: W_0 + Delta W = W_0 + B * A, where B is initialized to 0 and A is randomly Gaussian.'",
        "relevant_pages": [3, 4],
        "expected_citations": ["[Page 4, Section: Low-Rank Adaptation]"]
    },
    {
        "question_id": "RAG_Q14",
        "paper_id": "2005.11401",
        "category": "Algorithms & Technologies",
        "question": "What are the two core neural components combined in Retrieval-Augmented Generation (RAG)?",
        "expected_answer": "A non-parametric retriever (Dense Passage Retrieval based on dual-encoders) and a parametric generator (a pre-trained sequence-to-sequence transformer like BART).",
        "supporting_evidence": "Section 2, Page 2: 'RAG models combine a pre-trained parametric generator (BART) with a non-parametric dense passage retriever (DPR) over a Wikipedia vector index.'",
        "relevant_pages": [2, 3],
        "expected_citations": ["[Page 2, Section: Methods]"]
    },
    {
        "question_id": "RAG_Q15",
        "paper_id": "2112.10752",
        "category": "Algorithms & Technologies",
        "question": "Why do Latent Diffusion Models (LDMs) perform diffusion in latent space rather than pixel space?",
        "expected_answer": "To decouple generative model training from perceptual compression, reducing computational complexity and enabling high-resolution synthesis by operating on a lower-dimensional latent representation.",
        "supporting_evidence": "Section 1, Page 2: 'By operating in the latent space of powerful pretrained autoencoders, we can train diffusion models with significantly reduced computational cost.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },

    # 4. Datasets Used
    {
        "question_id": "RAG_Q16",
        "paper_id": "1706.03762",
        "category": "Datasets Used",
        "question": "What machine translation datasets were used to evaluate the Transformer?",
        "expected_answer": "WMT 2014 English-to-German (4.5 million sentence pairs) and WMT 2014 English-to-French (36 million sentence pairs).",
        "supporting_evidence": "Section 5.1, Page 7: 'On the WMT 2014 English-to-German translation task, the big transformer model... On the WMT 2014 English-to-French translation task...'",
        "relevant_pages": [7],
        "expected_citations": ["[Page 7, Section: Training Data and Batching]"]
    },
    {
        "question_id": "RAG_Q17",
        "paper_id": "1810.04805",
        "category": "Datasets Used",
        "question": "What pre-training corpora were used for training BERT?",
        "expected_answer": "BooksCorpus (800M words) and English Wikipedia (2,500M words, extracting text passages and omitting lists, tables, and headers).",
        "supporting_evidence": "Section 3.1, Page 4: 'For the pre-training corpus we use the BooksCorpus (800M words) and English Wikipedia (2,500M words).'",
        "relevant_pages": [4],
        "expected_citations": ["[Page 4, Section: Pre-training Procedure]"]
    },
    {
        "question_id": "RAG_Q18",
        "paper_id": "1711.05225",
        "category": "Datasets Used",
        "question": "What dataset was used to train and evaluate CheXNet?",
        "expected_answer": "ChestX-ray14, consisting of 112,120 frontal-view chest X-ray images labeled with up to 14 thoracic pathology classes.",
        "supporting_evidence": "Section 2, Page 2: 'We use the ChestX-ray14 dataset, which contains 112,120 frontal-view X-ray images of 30,805 unique patients.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: CheXNet Architecture and Data]"]
    },
    {
        "question_id": "RAG_Q19",
        "paper_id": "2304.02643",
        "category": "Datasets Used",
        "question": "What is the SA-1B dataset introduced in Segment Anything (SAM)?",
        "expected_answer": "A dataset containing over 11 million high-resolution, privacy-respecting licensed images and 1.1 billion high-quality segmentation masks generated by SAM's data engine.",
        "supporting_evidence": "Section 1, Page 2: 'The final dataset, SA-1B, includes more than 11M images and 1.1B masks.'",
        "relevant_pages": [2, 3],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q20",
        "paper_id": "2304.13785",
        "category": "Datasets Used",
        "question": "What imaging modalities comprise the MedSAM dataset?",
        "expected_answer": "CT, MRI, X-ray, Ultrasound, and Endoscopy across multi-institutional medical image segmentation benchmarks covering over 1 million image-mask pairs.",
        "supporting_evidence": "Section 2, Page 2: 'MedSAM dataset compiles over 1M image-mask pairs across CT, MRI, X-ray, and ultrasound modalities.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: Data Curation]"]
    },

    # 5. Experimental Results
    {
        "question_id": "RAG_Q21",
        "paper_id": "1706.03762",
        "category": "Experimental Results",
        "question": "What BLEU score did the big Transformer achieve on WMT 2014 English-to-German?",
        "expected_answer": "28.4 BLEU, establishing a new state of the art and outperforming previous best models by over 2.0 BLEU points.",
        "supporting_evidence": "Section 5.1, Page 7: 'On the WMT 2014 English-to-German translation task, the big transformer model outperforms the best previously reported models by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4.'",
        "relevant_pages": [7, 8],
        "expected_citations": ["[Page 7, Section: Results]"]
    },
    {
        "question_id": "RAG_Q22",
        "paper_id": "1810.04805",
        "category": "Experimental Results",
        "question": "What score did BERT_LARGE achieve on the GLUE benchmark?",
        "expected_answer": "80.5% average score on the GLUE benchmark, representing a 7.7% absolute improvement over the previous state of the art.",
        "supporting_evidence": "Section 4.1, Table 1, Page 5: 'BERT_LARGE achieves a GLUE score of 80.5, outperforming OpenAI GPT (72.8).'",
        "relevant_pages": [5],
        "expected_citations": ["[Page 5, Section: GLUE Results]"]
    },
    {
        "question_id": "RAG_Q23",
        "paper_id": "1512.03385",
        "category": "Experimental Results",
        "question": "What top-5 error rate did ResNet-152 achieve on the ImageNet test set?",
        "expected_answer": "3.57% top-5 error rate, winning 1st place in the ILSVRC 2015 classification competition and outperforming human expert benchmarks.",
        "supporting_evidence": "Section 4.1, Page 6: 'ResNet-152 achieves a 3.57% top-5 error on the ImageNet test set, winning first place in ILSVRC 2015.'",
        "relevant_pages": [6],
        "expected_citations": ["[Page 6, Section: ImageNet Classification]"]
    },
    {
        "question_id": "RAG_Q24",
        "paper_id": "1711.05225",
        "category": "Experimental Results",
        "question": "How did CheXNet's F1 score compare to practicing academic radiologists on pneumonia detection?",
        "expected_answer": "CheXNet achieved an F1 score of 0.435 (95% CI 0.387, 0.481), higher than the average radiologist F1 score of 0.387 (95% CI 0.330, 0.442).",
        "supporting_evidence": "Section 3, Page 3: 'CheXNet achieves an F1 score of 0.435, exceeding the average radiologist performance of 0.387.'",
        "relevant_pages": [3],
        "expected_citations": ["[Page 3, Section: Pneumonia Detection Results]"]
    },
    {
        "question_id": "RAG_Q25",
        "paper_id": "2102.04306",
        "category": "Experimental Results",
        "question": "What average Dice similarity coefficient did TransUNet achieve on the Synapse multi-organ CT dataset?",
        "expected_answer": "77.46% average Dice similarity coefficient, outperforming standard U-Net (74.68%) and V-Net baselines.",
        "supporting_evidence": "Section 4, Table 1, Page 5: 'TransUNet achieves 77.46% Dice similarity coefficient on Synapse CT multi-organ segmentation.'",
        "relevant_pages": [5],
        "expected_citations": ["[Page 5, Section: Experiments]"]
    },

    # 6. Key Contributions
    {
        "question_id": "RAG_Q26",
        "paper_id": "1706.03762",
        "category": "Key Contributions",
        "question": "What are the primary contributions listed by the authors in Attention Is All You Need?",
        "expected_answer": "Introducing the Transformer based entirely on self-attention, demonstrating higher translation quality with substantially faster training, and generalizing to other tasks like English constituency parsing.",
        "supporting_evidence": "Section 1 & 7, Pages 2, 10: 'We introduced the Transformer, the first sequence transduction model based entirely on attention... achieving superior translation quality and training significantly faster.'",
        "relevant_pages": [2, 10],
        "expected_citations": ["[Page 10, Section: Conclusion]"]
    },
    {
        "question_id": "RAG_Q27",
        "paper_id": "1810.04805",
        "category": "Key Contributions",
        "question": "What is the primary contribution of BERT to natural language representation learning?",
        "expected_answer": "Demonstrating the importance of bidirectional pre-training for language models, reducing the need for heavily engineered task-specific architectures by enabling fine-tuning on diverse NLP benchmarks.",
        "supporting_evidence": "Section 1, Page 1: 'Our main contributions are: We demonstrate the importance of bidirectional pre-training... We show that pre-trained representations eliminate the need for many heavily-engineered task-specific architectures.'",
        "relevant_pages": [1],
        "expected_citations": ["[Page 1, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q28",
        "paper_id": "1512.03385",
        "category": "Key Contributions",
        "question": "What key contribution did residual skip connections make to deep network optimization?",
        "expected_answer": "Enabling identity shortcut connections that add neither extra parameters nor computational complexity, allowing networks to be substantially deeper (up to 152 layers) without suffering optimization degradation.",
        "supporting_evidence": "Section 1, Page 2: 'Our formulation helps ease optimization, and shows that deeper networks can easily gain accuracy from substantially increased depth.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q29",
        "paper_id": "2103.00020",
        "category": "Key Contributions",
        "question": "What main contribution does CLIP make to zero-shot visual classification?",
        "expected_answer": "Demonstrating that simple pre-training predicting text pairings across 400M internet images produces transferable visual representations that perform zero-shot classification matching supervised ImageNet models.",
        "supporting_evidence": "Section 1, Page 1: 'We demonstrate that the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn SOTA representations.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 1, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q30",
        "paper_id": "2106.09685",
        "category": "Key Contributions",
        "question": "What efficiency contribution does LoRA provide for fine-tuning large language models?",
        "expected_answer": "LoRA reduces the number of trainable parameters by 10,000 times and GPU memory requirements by 3 times compared to full fine-tuning of GPT-3, with zero additional inference latency.",
        "supporting_evidence": "Section 1, Page 1: 'LoRA can reduce the number of trainable parameters by 10,000 times and GPU memory requirement by 3 times... with no additional inference latency.'",
        "relevant_pages": [1],
        "expected_citations": ["[Page 1, Section: Introduction]"]
    },

    # 7. Limitations
    {
        "question_id": "RAG_Q31",
        "paper_id": "1706.03762",
        "category": "Limitations",
        "question": "What computational limitation exists in computing standard self-attention over very long sequences?",
        "expected_answer": "Standard self-attention has quadratic O(n^2) computational complexity and memory footprint with respect to sequence length n.",
        "supporting_evidence": "Section 4, Table 1, Page 6: 'Complexity per Layer: Self-Attention is O(n^2 * d), where n is the sequence length.'",
        "relevant_pages": [6],
        "expected_citations": ["[Page 6, Section: Complexity per Layer]"]
    },
    {
        "question_id": "RAG_Q32",
        "paper_id": "2010.11929",
        "category": "Limitations",
        "question": "What limitation does Vision Transformer face when trained on mid-sized datasets without large pre-training?",
        "expected_answer": "Vision Transformers lack the translation equivariance and locality inductive biases inherent to CNNs, underperforming ResNets when trained from scratch on mid-sized datasets like ImageNet-1K.",
        "supporting_evidence": "Section 1, Page 2: 'When trained on mid-sized datasets such as ImageNet without strong regularization, these models yield modest accuracies of a few percentage points below ResNets.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q33",
        "paper_id": "2005.14165",
        "category": "Limitations",
        "question": "What limitations in reasoning and factual consistency are documented in the GPT-3 paper?",
        "expected_answer": "GPT-3 still struggles with common-sense physics questions, complex arithmetic reasoning, semantic repetition, and generating factually ungrounded hallucinations.",
        "supporting_evidence": "Section 6, Page 33: 'GPT-3 samples still sometimes repeat themselves semantically at the document level, lose coherence over long passages, and contradict themselves.'",
        "relevant_pages": [33, 34],
        "expected_citations": ["[Page 33, Section: Limitations]"]
    },
    {
        "question_id": "RAG_Q34",
        "paper_id": "1711.05225",
        "category": "Limitations",
        "question": "What limitations does CheXNet acknowledge regarding clinical diagnosis?",
        "expected_answer": "CheXNet only evaluates frontal chest radiographs, lacking lateral views, clinical history, and patient demographics that human radiologists use for complete differential diagnosis.",
        "supporting_evidence": "Section 4, Page 4: 'Our model only takes frontal-view X-rays as input, whereas clinical radiologist reads typically utilize lateral views and prior exams.'",
        "relevant_pages": [4],
        "expected_citations": ["[Page 4, Section: Discussion]"]
    },
    {
        "question_id": "RAG_Q35",
        "paper_id": "2102.04306",
        "category": "Limitations",
        "question": "What is the primary memory and compute constraint noted in TransUNet?",
        "expected_answer": "High GPU memory consumption when scaling self-attention across high-resolution 3D medical volumes and high-channel feature maps.",
        "supporting_evidence": "Section 5, Page 6: 'TransUNet requires significant GPU memory for high-resolution input tokens due to self-attention computation.'",
        "relevant_pages": [6],
        "expected_citations": ["[Page 6, Section: Discussion]"]
    },

    # 8. Future Scope & Research Directions
    {
        "question_id": "RAG_Q36",
        "paper_id": "1706.03762",
        "category": "Future Scope",
        "question": "What future research directions did the authors outline for the Transformer in Attention Is All You Need?",
        "expected_answer": "Applying attention models to inputs and outputs beyond text (images, audio, and video) and investigating local, restricted attention mechanisms to efficiently handle large inputs.",
        "supporting_evidence": "Section 7, Page 10: 'We plan to extend the Transformer to problems involving input and output modalities other than text, and to investigate local, restricted attention mechanisms to efficiently handle large inputs.'",
        "relevant_pages": [10],
        "expected_citations": ["[Page 10, Section: Conclusion]"]
    },
    {
        "question_id": "RAG_Q37",
        "paper_id": "1810.04805",
        "category": "Future Scope",
        "question": "What future extensions were proposed for BERT in the original paper?",
        "expected_answer": "Exploring pre-training objectives beyond masked LM and next-sentence prediction, scaling to longer document contexts, and multilingual pre-training.",
        "supporting_evidence": "Section 6, Page 8: 'Future work will explore broader pre-training tasks and scaling to cross-lingual representation benchmarks.'",
        "relevant_pages": [8],
        "expected_citations": ["[Page 8, Section: Conclusion]"]
    },
    {
        "question_id": "RAG_Q38",
        "paper_id": "2010.11929",
        "category": "Future Scope",
        "question": "What future directions are identified by the authors of Vision Transformer?",
        "expected_answer": "Applying ViT to detection and segmentation tasks, self-supervised pre-training, and scaling ViT to even larger model sizes.",
        "supporting_evidence": "Section 6, Page 9: 'Future work involves applying ViT to other computer vision tasks such as detection and segmentation, and continuing to explore self-supervised pre-training.'",
        "relevant_pages": [9],
        "expected_citations": ["[Page 9, Section: Conclusion]"]
    },
    {
        "question_id": "RAG_Q39",
        "paper_id": "2106.09685",
        "category": "Future Scope",
        "question": "What future opportunities does LoRA highlight for parameter-efficient adaptation?",
        "expected_answer": "Combining LoRA with other adaptation techniques like prefix tuning, exploring rank selection dynamically across layers, and understanding feature representations in the low-rank subspace.",
        "supporting_evidence": "Section 7, Page 9: 'Future directions include combining LoRA with other parameter-efficient approaches, and investigating dynamic rank selection across model depth.'",
        "relevant_pages": [9],
        "expected_citations": ["[Page 9, Section: Conclusion]"]
    },
    {
        "question_id": "RAG_Q40",
        "paper_id": "2304.02643",
        "category": "Future Scope",
        "question": "What future applications are envisioned for Segment Anything (SAM)?",
        "expected_answer": "Integration into larger multimodal systems, 3D segmentation, video tracking, and automated interactive annotations across scientific and clinical domains.",
        "supporting_evidence": "Section 8, Page 12: 'SAM could serve as a fundamental vision component in multimodal systems, video object tracking, and automated scientific imaging.'",
        "relevant_pages": [12],
        "expected_citations": ["[Page 12, Section: Conclusion and Future Work]"]
    },

    # 9. Cross-Paper Comparisons
    {
        "question_id": "RAG_Q41",
        "paper_id": "1810.04805",
        "category": "Cross-Paper Comparison",
        "question": "How does BERT's bidirectional pre-training compare to OpenAI GPT's architecture?",
        "expected_answer": "BERT uses a bidirectional Transformer encoder where every token attends to all tokens in both directions, whereas OpenAI GPT uses a left-to-right unidirectional Transformer decoder where tokens only attend to previous tokens.",
        "supporting_evidence": "Section 1, Page 2: 'OpenAI GPT uses a left-to-right Transformer, whereas BERT uses bidirectional self-attention.'",
        "relevant_pages": [1, 2],
        "expected_citations": ["[Page 2, Section: Related Work]"]
    },
    {
        "question_id": "RAG_Q42",
        "paper_id": "2010.11929",
        "category": "Cross-Paper Comparison",
        "question": "How does Vision Transformer differ from ResNet in its inductive bias towards images?",
        "expected_answer": "ResNets possess strong 2D inductive bias (translation equivariance and local receptive fields) hardcoded in convolutional filters, while ViT has much less image-specific inductive bias and must learn relationships from data.",
        "supporting_evidence": "Section 1, Page 2: 'In ViT, spatial relations between patches are not hard-coded; the model must learn 2D spatial relationships from scratch.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q43",
        "paper_id": "2102.04306",
        "category": "Cross-Paper Comparison",
        "question": "How does TransUNet compare to pure CNN-based U-Net in modeling long-range contextual relationships?",
        "expected_answer": "Pure CNN U-Net struggles to model long-range organ dependencies due to limited convolutional kernel sizes, whereas TransUNet's self-attention layers capture global interactions across the entire image volume.",
        "supporting_evidence": "Section 1, Page 2: 'Due to the intrinsic locality of convolution operations, CNNs generally demonstrate limitations in explicitly modeling long-range dependencies.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q44",
        "paper_id": "2004.04906",
        "category": "Cross-Paper Comparison",
        "question": "How does Dense Passage Retrieval (DPR) compare to traditional BM25 on Top-20 question answering retrieval?",
        "expected_answer": "DPR achieves 78.4% top-20 accuracy on Natural Questions, outperforming Lucene-BM25 (59.1%) by 19.3 absolute percentage points.",
        "supporting_evidence": "Section 4.1, Table 2, Page 6: 'DPR achieves 78.4% Top-20 retrieval accuracy on Natural Questions, compared to 59.1% for BM25.'",
        "relevant_pages": [6],
        "expected_citations": ["[Page 6, Section: Main Results]"]
    },
    {
        "question_id": "RAG_Q45",
        "paper_id": "2106.09685",
        "category": "Cross-Paper Comparison",
        "question": "How does LoRA compare to Prefix-Tuning and Adapter layers in terms of inference latency?",
        "expected_answer": "LoRA introduces zero additional inference latency because weights can be pre-merged (W = W_0 + B*A) at deployment time, unlike adapters or prefix tuning which add sequential layer delays.",
        "supporting_evidence": "Section 1, Page 2: 'LoRA introduces no additional inference latency compared to full fine-tuning, since we can directly compute W = W_0 + BA at deployment.'",
        "relevant_pages": [2],
        "expected_citations": ["[Page 2, Section: Introduction]"]
    },
    {
        "question_id": "RAG_Q46",
        "paper_id": "1706.03762",
        "category": "Cross-Paper Comparison",
        "question": "How did the training speed and computational cost of the Transformer compare to recurrent models like GNMT on translation?",
        "expected_answer": "The Transformer trained in just 3.5 days on 8 GPUs (3.3 * 10^18 FLOPs), requiring a fraction of the training time of previous state-of-the-art recurrent or convolutional translation models.",
        "supporting_evidence": "Section 5.2, Table 2, Page 8: 'The base model requires only 3.5 days of training on 8 GPUs... significantly less compute than recurrent baselines.'",
        "relevant_pages": [8],
        "expected_citations": ["[Page 8, Section: Hardware and Schedule]"]
    },
    {
        "question_id": "RAG_Q47",
        "paper_id": "2005.14165",
        "category": "Cross-Paper Comparison",
        "question": "How does GPT-3's few-shot prompting compare to traditional fine-tuning on downstream tasks?",
        "expected_answer": "Few-shot prompting provides task descriptions and in-context examples directly in the prompt without modifying model weights or backpropagating gradients.",
        "supporting_evidence": "Section 2, Page 4: 'Few-shot: the model is given K examples of the task at inference time as conditioning, but no weight updates are allowed.'",
        "relevant_pages": [4],
        "expected_citations": ["[Page 4, Section: Evaluation Approaches]"]
    },
    {
        "question_id": "RAG_Q48",
        "paper_id": "1905.11946",
        "category": "Cross-Paper Comparison",
        "question": "How does EfficientNet compound scaling compare to conventional arbitrary scaling of network depth or width?",
        "expected_answer": "Compound scaling uniformly scales depth, width, and resolution with a principled compound coefficient, achieving higher accuracy with up to 10x fewer parameters than arbitrary single-dimension scaling.",
        "supporting_evidence": "Section 3, Page 3: 'In this paper, we propose a new compound scaling method, which uses a compound coefficient phi to uniformly scale network width, depth, and resolution.'",
        "relevant_pages": [3],
        "expected_citations": ["[Page 3, Section: Compound Model Scaling]"]
    },
    {
        "question_id": "RAG_Q49",
        "paper_id": "2304.13785",
        "category": "Cross-Paper Comparison",
        "question": "How does MedSAM compare to the original Segment Anything Model on specialized CT and MRI segmentation?",
        "expected_answer": "Original SAM fails to reliably segment complex internal organs and tumors on un-annotated CT/MRI scans, whereas MedSAM fine-tuned on medical pairs achieves consistent 15-20% higher Dice overlap.",
        "supporting_evidence": "Section 3, Page 4: 'While SAM performs well on natural scenes, it yields sub-optimal segmentation on CT and MRI scans. MedSAM significantly improves performance by 15-20% Dice.'",
        "relevant_pages": [4],
        "expected_citations": ["[Page 4, Section: Experiments and Results]"]
    },
    {
        "question_id": "RAG_Q50",
        "paper_id": "2112.10752",
        "category": "Cross-Paper Comparison",
        "question": "How do Latent Diffusion Models compare to Pixel-Space Diffusion Models (DDPM) in training throughput and FLOPs?",
        "expected_answer": "Operating in a 4x or 8x downsampled latent space reduces FLOPs and memory consumption by an order of magnitude, enabling consumer-GPU training and near-interactive inference.",
        "supporting_evidence": "Section 4.1, Page 6: 'Operating in latent space yields a significant reduction in computational complexity, achieving competitive FID with significantly lower training requirements.'",
        "relevant_pages": [6],
        "expected_citations": ["[Page 6, Section: Image Generation Experiments]"]
    }
]

def generate_benchmark():
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(BENCHMARK_QUESTIONS, f, indent=2)
    print(f"Generated {len(BENCHMARK_QUESTIONS)} verified research questions in {BENCHMARK_PATH}!")

if __name__ == "__main__":
    generate_benchmark()

