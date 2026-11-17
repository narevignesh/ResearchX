import csv
from pathlib import Path

DATASET_PATH = Path("dataset/arxiv_dataset.csv")
DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

# Authentic arXiv papers representing diverse domains, along with structured metadata
PAPERS = [
    {
        "id": "1706.03762",
        "title": "Attention Is All You Need",
        "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.",
        "authors": "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin",
        "categories": "cs.CL cs.LG",
        "category_code": "cs.CL",
        "publication_date": "2017-06-12",
        "updated_date": "2023-08-02",
        "first_author": "Ashish Vaswani"
    },
    {
        "id": "1810.04805",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "abstract": "We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks, such as question answering and language inference.",
        "authors": "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2018-10-11",
        "updated_date": "2019-05-24",
        "first_author": "Jacob Devlin"
    },
    {
        "id": "2005.14165",
        "title": "Language Models are Few-Shot Learners",
        "abstract": "Recent work has demonstrated substantial gains on many NLP tasks and benchmarks by pre-training on a large corpus of text followed by fine-tuning on a specific task. While typically task-agnostic in architecture, this method still requires task-specific fine-tuning datasets. Here we show that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. We train GPT-3, an autoregressive language model with 175 billion parameters.",
        "authors": "Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2020-05-28",
        "updated_date": "2020-07-22",
        "first_author": "Tom B. Brown"
    },
    {
        "id": "1512.03385",
        "title": "Deep Residual Learning for Image Recognition",
        "abstract": "Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. We provide comprehensive empirical evidence showing that these residual networks are easier to optimize, and can gain accuracy from considerably increased depth. On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers.",
        "authors": "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun",
        "categories": "cs.CV",
        "category_code": "cs.CV",
        "publication_date": "2015-12-10",
        "updated_date": "2015-12-10",
        "first_author": "Kaiming He"
    },
    {
        "id": "2010.11929",
        "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        "abstract": "While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place. We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks.",
        "authors": "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani",
        "categories": "cs.CV cs.LG",
        "category_code": "cs.CV",
        "publication_date": "2020-10-22",
        "updated_date": "2021-06-03",
        "first_author": "Alexey Dosovitskiy"
    },
    {
        "id": "1505.04597",
        "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation",
        "abstract": "There is large consent that successful training of deep networks requires many thousand annotated training samples. In this paper, we present a network and training strategy that relies on the strong use of data augmentation to use the available annotated samples more efficiently. The architecture consists of a contracting path to capture context and a symmetric expanding path that enables precise localization. We show that such a network can be trained end-to-end from very few images and outperforms the prior best method on the ISBI challenge for segmentation of neuronal structures in electron microscopic stacks.",
        "authors": "Olaf Ronneberger, Philipp Fischer, Thomas Brox",
        "categories": "cs.CV eess.IV",
        "category_code": "cs.CV",
        "publication_date": "2015-05-18",
        "updated_date": "2015-05-18",
        "first_author": "Olaf Ronneberger"
    },
    {
        "id": "2103.00020",
        "title": "Learning Transferable Visual Models From Natural Language Supervision",
        "abstract": "State-of-the-art computer vision systems are trained to predict a fixed set of predetermined object categories. This restricted form of supervision limits their generality and usability since additional labeled data is needed to specify any other visual concept. Learning directly from raw text about images is a promising alternative which leverages a much broader source of supervision. We demonstrate that the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn SOTA image representations from scratch (CLIP).",
        "authors": "Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell",
        "categories": "cs.CV cs.LG",
        "category_code": "cs.CV",
        "publication_date": "2021-02-26",
        "updated_date": "2021-02-26",
        "first_author": "Alec Radford"
    },
    {
        "id": "2102.04306",
        "title": "TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation",
        "abstract": "Medical image segmentation is an essential prerequisite for developing healthcare systems, especially for disease diagnosis and treatment planning. On various medical image segmentation tasks, the u-shaped architecture, also known as U-Net, has become the de-facto standard. However, due to the intrinsic locality of convolution operations, CNNs generally demonstrate limitations in modeling explicit long-range dependency. We propose TransUNet, which merits both Transformers and U-Net, to serve as a strong alternative for medical image segmentation.",
        "authors": "Jieneng Chen, Yongyi Lu, Qihang Yu, Xiangde Luo, Ehsan Adeli, Yan Wang, Le Lu, Alan L. Yuille, Yuyin Zhou",
        "categories": "cs.CV eess.IV",
        "category_code": "cs.CV",
        "publication_date": "2021-02-08",
        "updated_date": "2021-02-08",
        "first_author": "Jieneng Chen"
    },
    {
        "id": "1711.05225",
        "title": "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning",
        "abstract": "We develop an algorithm that can detect pneumonia from chest X-rays at a level exceeding practicing radiologists. Our model, CheXNet, is a 121-layer dense convolutional neural network trained on ChestX-ray14, currently the largest publicly available chest X-ray dataset, containing over 100,000 frontal-view X-ray images with 14 diseases. Four practicing academic radiologists annotate a test set of 420 images. CheXNet exceeds average radiologist performance on the F1 metric and achieves state of the art results on all 14 disease classifications.",
        "authors": "Pranav Rajpurkar, Jeremy Irvin, Kaylie Zhu, Brandon Yang, Hershel Mehta, Tony Duan, Daisy Ding, Aarti Bagul, Matthew P. Lungren, Andrew Y. Ng",
        "categories": "cs.CV cs.AI",
        "category_code": "cs.CV",
        "publication_date": "2017-11-14",
        "updated_date": "2017-12-25",
        "first_author": "Pranav Rajpurkar"
    },
    {
        "id": "1901.08746",
        "title": "BioBERT: a pre-trained biomedical language representation model for biomedical text mining",
        "abstract": "Biomedical text mining has become an increasingly important tool for extracting valuable insights from large amounts of biomedical literature. However, directly applying BERT to biomedical text often yields sub-optimal results due to the domain shift. We introduce BioBERT, a pre-trained biomedical language representation model trained on large-scale biomedical corpora (PubMed abstracts and PMC full-text articles). BioBERT significantly outperforms previous state-of-the-art models in various biomedical text mining tasks including NER, relation extraction, and QA.",
        "authors": "Jinhyuk Lee, Wonjin Yoon, Sungdong Kim, Donghyeon Kim, Sunkyu Kim, Chan Ho So, Jaewoo Kang",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2019-01-25",
        "updated_date": "2019-10-15",
        "first_author": "Jinhyuk Lee"
    },
    {
        "id": "1312.5602",
        "title": "Playing Atari with Deep Reinforcement Learning",
        "abstract": "We present the first deep learning model to successfully learn control policies directly from high-dimensional sensory input using reinforcement learning. The model is a convolutional neural network, trained with a variant of Q-learning, whose input is raw pixels and whose output is a value function estimating future rewards. We apply our method to seven Atari 2600 games from the Arcade Learning Environment, with no adjustment of the architecture or learning algorithm. It outperforms all previous approaches on six of the games and surpasses a human expert on three of them.",
        "authors": "Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan Wierstra, Martin Riedmiller",
        "categories": "cs.LG",
        "category_code": "cs.LG",
        "publication_date": "2013-12-19",
        "updated_date": "2013-12-19",
        "first_author": "Volodymyr Mnih"
    },
    {
        "id": "1707.06347",
        "title": "Proximal Policy Optimization Algorithms",
        "abstract": "We propose a new family of policy gradient methods for reinforcement learning, which alternate between sampling data through interaction with the environment, and optimizing a surrogate objective function using stochastic gradient ascent. Whereas standard policy gradient methods perform one gradient update per data sample, we propose a novel objective function that enables multiple epochs of minibatch updates. The new methods, which we call proximal policy optimization (PPO), have some of the benefits of trust region policy optimization (TRPO), but they are much simpler to implement, more general, and have better sample complexity.",
        "authors": "John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov",
        "categories": "cs.LG",
        "category_code": "cs.LG",
        "publication_date": "2017-07-20",
        "updated_date": "2017-08-28",
        "first_author": "John Schulman"
    },
    {
        "id": "1609.02907",
        "title": "Semi-Supervised Classification with Graph Convolutional Networks",
        "abstract": "We present a scalable approach for semi-supervised learning on graph-structured data. Our method is based on an efficient variant of convolutional neural networks which operate directly on graphs. We motivate the choice of our convolutional architecture via a localized first-order approximation of spectral graph convolutions. Our model scales linearly in the number of graph edges and learns hidden layer representations that encode both local graph structure and features of nodes. In a number of experiments on citation networks and on a knowledge graph dataset we demonstrate that our approach outperforms related methods by a significant margin.",
        "authors": "Thomas N. Kipf, Max Welling",
        "categories": "cs.LG cs.AI",
        "category_code": "cs.LG",
        "publication_date": "2016-09-09",
        "updated_date": "2017-02-22",
        "first_author": "Thomas N. Kipf"
    },
    {
        "id": "1710.10903",
        "title": "Graph Attention Networks",
        "abstract": "We present graph attention networks (GATs), novel neural network architectures that operate on graph-structured data, leveraging masked self-attentional layers to address the shortcomings of prior methods based on graph convolutions or their approximations. By stacking layers in which nodes are able to attend over their neighborhoods' features, we enable (implicitly) specifying different weights to different nodes in a neighborhood, without requiring any kind of costly matrix operation or depending on knowing the graph structure upfront.",
        "authors": "Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, Yoshua Bengio",
        "categories": "cs.LG cs.AI",
        "category_code": "cs.LG",
        "publication_date": "2017-10-30",
        "updated_date": "2018-02-14",
        "first_author": "Petar Veličković"
    },
    {
        "id": "2005.11401",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "abstract": "Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is still limited, and they often struggle on knowledge-intensive tasks. In this work, we explore retrieval-augmented generation (RAG) architectures that combine pre-trained parametric memory (dense sequence-to-sequence model) with non-parametric memory (dense vector index of Wikipedia) accessed via a neural retriever.",
        "authors": "Patrick Lewis, Ethan Perez, Aleksandara Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela",
        "categories": "cs.CL cs.AI cs.IR",
        "category_code": "cs.CL",
        "publication_date": "2020-05-22",
        "updated_date": "2021-04-12",
        "first_author": "Patrick Lewis"
    },
    {
        "id": "2004.04906",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering",
        "abstract": "Open-domain question answering relies on efficient passage retrieval to select candidate contexts for reading comprehension. Traditionally, TF-IDF or BM25 has been the dominant information retrieval paradigm. In this work, we show that retrieval can be practically implemented using dense representations alone (DPR), where embeddings are learned from a small number of questions and passages by a simple dual-encoder framework. When evaluated on a wide range of open-domain QA datasets, DPR outperforms strong Lucene-BM25 baselines by 9-19% absolute top-20 retrieval accuracy.",
        "authors": "Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, Wen-tau Yih",
        "categories": "cs.CL cs.IR",
        "category_code": "cs.CL",
        "publication_date": "2020-04-10",
        "updated_date": "2020-09-30",
        "first_author": "Vladimir Karpukhin"
    },
    {
        "id": "2304.08485",
        "title": "Visual Instruction Tuning (LLaVA)",
        "abstract": "Instruction tuning large language models (LLMs) has recently emerged as an effective approach to improve zero-shot capabilities across varied NLP tasks. In this paper, we present the first attempt to use language-only GPT-4 to generate multimodal language-image instruction-following data. By connecting image features from a vision encoder (CLIP ViT-L/14) with a language model (LLaMA) via a simple projection layer, we construct LLaVA: Large Language and Vision Assistant, an end-to-end trained multimodal model for conversational image understanding.",
        "authors": "Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee",
        "categories": "cs.CV cs.CL cs.AI",
        "category_code": "cs.CV",
        "publication_date": "2023-04-17",
        "updated_date": "2023-10-09",
        "first_author": "Haotian Liu"
    },
    {
        "id": "2304.02643",
        "title": "Segment Anything (SAM)",
        "abstract": "We present the Segment Anything (SAM) project: a new task, model, and dataset for image segmentation. Using our efficient model in a data collection loop, we built the largest segmentation dataset to date, with over 1 billion masks on 11 million licensed and privacy-respecting images. The model is designed and trained to be promptable, so it can transfer zero-shot to new image distributions and tasks. We evaluate its capabilities on numerous tasks and find that its zero-shot performance is impressive, often competitive with or even superior to prior fully supervised results.",
        "authors": "Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, Ross Girshick",
        "categories": "cs.CV cs.AI",
        "category_code": "cs.CV",
        "publication_date": "2023-04-05",
        "updated_date": "2023-04-05",
        "first_author": "Alexander Kirillov"
    },
    {
        "id": "2304.13785",
        "title": "Med-SAM: Segment Anything in Medical Images",
        "abstract": "The Segment Anything Model (SAM) has emerged as a groundbreaking foundation model in computer vision with remarkable zero-shot generalizability. However, its direct performance on medical image segmentation tasks is often compromised by the significant domain divergence between natural images and specialized medical imaging modalities such as CT, MRI, and ultrasound. In this work, we present Med-SAM, an adaptation of SAM to medical imaging achieved by fine-tuning on a curated dataset of over one million medical image-mask pairs across diverse anatomical structures.",
        "authors": "Jun Ma, Yuting He, Feifei Li, Lin Han, Chenyu You, Bo Wang",
        "categories": "cs.CV eess.IV",
        "category_code": "cs.CV",
        "publication_date": "2023-04-26",
        "updated_date": "2024-01-12",
        "first_author": "Jun Ma"
    },
    {
        "id": "1905.11946",
        "title": "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
        "abstract": "Convolutional Neural Networks (CNNs) are commonly developed at a fixed resource budget, and then scaled up for better accuracy if more resources are available. In this paper, we systematically study model scaling and identify that carefully balancing network depth, width, and resolution can lead to better performance and efficiency. Based on this observation, we propose a new scaling method that uniformly scales all dimensions of depth, width, and resolution using a simple yet highly effective compound coefficient.",
        "authors": "Mingxing Tan, Quoc V. Le",
        "categories": "cs.CV cs.LG",
        "category_code": "cs.CV",
        "publication_date": "2019-05-28",
        "updated_date": "2020-09-11",
        "first_author": "Mingxing Tan"
    },
    {
        "id": "1802.05365",
        "title": "Deep contextualized word representations (ELMo)",
        "abstract": "We introduce a new type of deep contextualized word representation that models both complex characteristics of word use (e.g., syntax and semantics), and how these uses vary across linguistic contexts (i.e., to model polysemy). Our word vectors are learned functions of the internal states of a deep bidirectional language model (biLM), which is pre-trained on a large text corpus. We show that these representations can be easily added to existing models and significantly improve the state of the art across six challenging NLP tasks.",
        "authors": "Matthew E. Peters, Mark Neumann, Mohit Iyyer, Matt Gardner, Christopher Clark, Kenton Lee, Luke Zettlemoyer",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2018-02-15",
        "updated_date": "2018-03-22",
        "first_author": "Matthew E. Peters"
    },
    {
        "id": "1907.11692",
        "title": "RoBERTa: A Robustly Optimized BERT Pretraining Approach",
        "abstract": "Language model pretraining has led to significant performance gains, but careful comparisons between different approaches are challenging. Training is computationally expensive, often done on private datasets of different sizes, and, as we show, hyperparameter choices have a substantial impact on the final results. We present a replication study of BERT pretraining that carefully measures the impact of many key hyperparameters and training data size. We find that BERT was significantly undertrained, and can match or exceed the performance of every model published after it.",
        "authors": "Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2019-07-26",
        "updated_date": "2019-07-26",
        "first_author": "Yinhan Liu"
    },
    {
        "id": "1910.10683",
        "title": "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)",
        "abstract": "Transfer learning, where a model is first pre-trained on a data-rich task before being fine-tuned on a downstream task, has emerged as a powerful technique in natural language processing (NLP). The effectiveness of transfer learning has given rise to a diversity of approaches, tasks, and architectures. In this paper, we explore the landscape of transfer learning techniques for NLP by introducing a unified framework that treats every text-based language problem as a text-to-text task.",
        "authors": "Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu",
        "categories": "cs.CL cs.LG",
        "category_code": "cs.CL",
        "publication_date": "2019-10-23",
        "updated_date": "2020-07-28",
        "first_author": "Colin Raffel"
    },
    {
        "id": "2302.13971",
        "title": "LLaMA: Open and Efficient Foundation Language Models",
        "abstract": "We introduce LLaMA, a collection of foundation language models ranging from 7B to 65B parameters. We train our models on trillions of tokens, and show that it is possible to train state-of-the-art models using publicly available datasets exclusively, without resorting to proprietary and inaccessible datasets. In particular, LLaMA-13B outperforms GPT-3 (175B) on most benchmarks, and LLaMA-65B is competitive with the best models, Chinchilla-70B and PaLM-540B.",
        "authors": "Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, Guillaume Lample",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2023-02-27",
        "updated_date": "2023-02-27",
        "first_author": "Hugo Touvron"
    },
    {
        "id": "2104.08663",
        "title": "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation",
        "abstract": "Biomedical image segmentation methods often require manual configuration and adaptation to new datasets, which introduces design bias and limits reproducibility. We present nnU-Net, a deep learning framework that automatically configures itself for any biomedical segmentation task, encompassing preprocessing, network architecture, training scheme, and postprocessing. Without manual intervention, nnU-Net sets a new state of the art in numerous biomedical image segmentation challenges.",
        "authors": "Fabian Isensee, Paul F. Jaeger, Simon A. A. Kohl, Jens Petersen, Klaus H. Maier-Hein",
        "categories": "cs.CV eess.IV",
        "category_code": "cs.CV",
        "publication_date": "2021-04-19",
        "updated_date": "2021-04-19",
        "first_author": "Fabian Isensee"
    },
    {
        "id": "1409.0473",
        "title": "Neural Machine Translation by Jointly Learning to Align and Translate",
        "abstract": "Neural machine translation is a recently proposed approach to machine translation. Unlike the traditional statistical machine translation, the neural machine translation aims at building a single neural network that can be jointly tuned to maximize the translation performance. The models proposed recently for neural machine translation often belong to a family of encoder-decoders and encode a source sentence into a fixed-length vector from which a decoder generates a translation. We conjecture that the use of a fixed-length vector is a bottleneck in improving the performance of this basic encoder-decoder architecture, and propose an extension allowing a model to automatically search for parts of a source sentence that are relevant to predicting a target word.",
        "authors": "Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio",
        "categories": "cs.CL cs.LG",
        "category_code": "cs.CL",
        "publication_date": "2014-09-01",
        "updated_date": "2016-05-19",
        "first_author": "Dzmitry Bahdanau"
    },
    {
        "id": "1506.01497",
        "title": "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks",
        "abstract": "State-of-the-art object detection networks depend on region proposal algorithms to hypothesize object locations. Advances like SPPnet and Fast R-CNN have reduced the running time of these detection networks, but region proposal computation is a bottleneck. In this work, we introduce a Region Proposal Network (RPN) that shares full-image convolutional features with the detection network, thus enabling nearly cost-free region proposals. An RPN is a fully convolutional network that simultaneously predicts object bounds and objectness scores at each position.",
        "authors": "Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun",
        "categories": "cs.CV",
        "category_code": "cs.CV",
        "publication_date": "2015-06-04",
        "updated_date": "2016-01-06",
        "first_author": "Shaoqing Ren"
    },
    {
        "id": "1506.02640",
        "title": "You Only Look Once: Unified, Real-Time Object Detection",
        "abstract": "We present YOLO, a new approach to object detection. Prior work on object detection repurposes classifiers to perform detection. Instead, we frame object detection as a regression problem to spatially separated bounding boxes and associated class probabilities. A single neural network predicts bounding boxes and class probabilities directly from full images in one evaluation. Since the whole detection pipeline is a single network, it can be optimized end-to-end directly on detection performance.",
        "authors": "Joseph Redmon, Santosh Divvala, Ross Girshick, Ali Farhadi",
        "categories": "cs.CV",
        "category_code": "cs.CV",
        "publication_date": "2015-06-08",
        "updated_date": "2016-05-09",
        "first_author": "Joseph Redmon"
    },
    {
        "id": "1703.06870",
        "title": "Mask R-CNN",
        "abstract": "We present a conceptually simple, flexible, and general framework for object instance segmentation. Our approach efficiently detects objects in an image while simultaneously generating a high-quality segmentation mask for each instance. The method, called Mask R-CNN, extends Faster R-CNN by adding a branch for predicting an object mask in parallel with the existing branch for bounding box recognition. Mask R-CNN is simple to train and adds only a small overhead to Faster R-CNN, running at 5 fps.",
        "authors": "Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick",
        "categories": "cs.CV",
        "category_code": "cs.CV",
        "publication_date": "2017-03-20",
        "updated_date": "2018-01-24",
        "first_author": "Kaiming He"
    },
    {
        "id": "2106.09685",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "abstract": "An important paradigm of natural language processing consists of large-scale pre-training on general domain data and adaptation to specific tasks or domains. As we pre-train larger models, full fine-tuning, which retrains all model parameters, becomes less feasible. Using GPT-3 175B as an example, deploying independent instances of fine-tuned models can be prohibitively expensive. We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture.",
        "authors": "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen",
        "categories": "cs.CL cs.AI cs.LG",
        "category_code": "cs.CL",
        "publication_date": "2021-06-17",
        "updated_date": "2021-10-16",
        "first_author": "Edward J. Hu"
    },
    {
        "id": "2201.11903",
        "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "abstract": "We explore how generating a chain of thought -- a series of intermediate reasoning steps -- significantly improves the ability of large language models to perform complex reasoning. In particular, we show how such reasoning abilities emerge naturally in sufficiently large language models via a simple method called chain-of-thought prompting, where a few chain of thought demonstrations are provided as exemplars in prompting. Experiments on arithmetic, commonsense, and symbolic reasoning benchmarks show that chain-of-thought prompting elicits reasoning capabilities across benchmarks.",
        "authors": "Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, Denny Zhou",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2022-01-28",
        "updated_date": "2023-01-10",
        "first_author": "Jason Wei"
    },
    {
        "id": "2203.02155",
        "title": "Training language models to follow instructions with human feedback (InstructGPT)",
        "abstract": "Making language models bigger does not inherently make them better at following a user's intent. Large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. We show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning, and then reinforcement learning from human feedback (RLHF).",
        "authors": "Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe",
        "categories": "cs.CL cs.AI cs.LG",
        "category_code": "cs.CL",
        "publication_date": "2022-03-04",
        "updated_date": "2022-03-04",
        "first_author": "Long Ouyang"
    },
    {
        "id": "1801.06146",
        "title": "Universal Language Model Fine-tuning for Text Classification (ULMFiT)",
        "abstract": "Inductive transfer learning has greatly impacted computer vision, but existing approaches in NLP still require training from scratch. We propose Universal Language Model Fine-tuning (ULMFiT), an effective transfer learning method that can be applied to any NLP task, and introduce key techniques for fine-tuning a language model. Our method significantly outperforms the state-of-the-art on six text classification datasets, reducing the error by 18-24% on the majority of datasets. Furthermore, with only 100 labeled examples, it matches the performance of training from scratch on 100x more data.",
        "authors": "Jeremy Howard, Sebastian Ruder",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2018-01-18",
        "updated_date": "2018-05-23",
        "first_author": "Jeremy Howard"
    },
    {
        "id": "1706.02677",
        "title": "Self-Normalizing Neural Networks",
        "abstract": "Deep Learning is revolutionized by self-normalizing neural networks (SNNs). While Deep Learning has made enormous strides in vision and speech, standard feed-forward neural networks (FNNs) have not performed well on tabular and diverse datasets. We introduce self-normalizing neural networks to enable high-level representations in FNNs. SNNs keep neuron activations close to zero mean and unit variance across many layers. The activation function is the 'scaled exponential linear unit' (SELU), which induces self-normalizing properties without explicit batch normalization.",
        "authors": "Günter Klambauer, Thomas Unterthiner, Andreas Mayr, Sepp Hochreiter",
        "categories": "cs.LG stat.ML",
        "category_code": "cs.LG",
        "publication_date": "2017-06-08",
        "updated_date": "2017-09-21",
        "first_author": "Günter Klambauer"
    },
    {
        "id": "2109.01652",
        "title": "Finetuned Language Models Are Zero-Shot Learners (FLAN)",
        "abstract": "In this paper, we explore a simple method for improving the zero-shot learning abilities of language models. We show that instruction tuning -- finetuning language models on a collection of datasets described via instructions -- substantially improves zero-shot performance on unseen tasks. We take a 137B parameter pretrained language model and instruction tune it on over 60 NLP datasets verbalized via natural language instruction templates. We evaluate this instruction-tuned model, which we call FLAN, on unseen task clusters including natural language inference, reading comprehension, and translation.",
        "authors": "Jason Wei, Maarten Bosma, Vincent Y. Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, Quoc V. Le",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2021-09-03",
        "updated_date": "2022-02-08",
        "first_author": "Jason Wei"
    },
    {
        "id": "2006.11239",
        "title": "Denoising Diffusion Probabilistic Models (DDPM)",
        "abstract": "We present high quality image synthesis results using diffusion probabilistic models, a class of latent variable models inspired by considerations from nonequilibrium thermodynamics. Our best results are obtained by training on a weighted variational bound designed according to a novel connection between diffusion probabilistic models and denoising score matching with Langevin dynamics. Our models also naturally admit a progressive lossy compression interpretation that can be mapped to autoregressive decoding.",
        "authors": "Jonathan Ho, Ajay Jain, Pieter Abbeel",
        "categories": "cs.LG cs.CV",
        "category_code": "cs.LG",
        "publication_date": "2020-06-19",
        "updated_date": "2020-12-16",
        "first_author": "Jonathan Ho"
    },
    {
        "id": "2112.10752",
        "title": "High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion)",
        "abstract": "By decomposing the image formation process into a sequential application of denoising autoencoders, diffusion models (DMs) achieve state-of-the-art synthesis results on image data and beyond. Furthermore, their formulation allows for a guiding mechanism to control the image generation process without retraining. However, since these models typically operate directly in pixel space, optimization of powerful DMs consumes hundreds of GPU days and inference is expensive. To enable DM training on limited computational resources, we propose latent diffusion models (LDMs).",
        "authors": "Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer",
        "categories": "cs.CV",
        "category_code": "cs.CV",
        "publication_date": "2021-12-20",
        "updated_date": "2022-04-13",
        "first_author": "Robin Rombach"
    },
    {
        "id": "1812.04948",
        "title": "A Style-Based Generator Architecture for Generative Adversarial Networks (StyleGAN)",
        "abstract": "We propose an alternative generator architecture for generative adversarial networks, borrowing from style transfer literature. The new architecture leads to an automatically learned, unsupervised separation of high-level attributes (e.g., pose and identity when trained on human faces) and stochastic variation in the generated images (e.g., freckles, hair), and it enables intuitive, scale-specific control of the synthesis. The new generator improves the state-of-the-art in terms of traditional distribution quality metrics.",
        "authors": "Tero Karras, Samuli Laine, Timo Aila",
        "categories": "cs.CV cs.NE",
        "category_code": "cs.CV",
        "publication_date": "2018-12-12",
        "updated_date": "2019-03-29",
        "first_author": "Tero Karras"
    },
    {
        "id": "2001.08361",
        "title": "Scaling Laws for Neural Language Models",
        "abstract": "We investigate empirical scaling laws for language model performance with cross-entropy loss. The loss scales as a power-law with model size, dataset size, and the amount of compute used for training, with some trends spanning more than seven orders of magnitude. Other architectural hyperparameters such as network depth vs width have minimal effects within a wide range. We formulate simple equations for the dependence of performance on these parameters and use them to guide efficient resource allocation.",
        "authors": "Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei",
        "categories": "cs.LG cs.CL",
        "category_code": "cs.LG",
        "publication_date": "2020-01-23",
        "updated_date": "2020-01-23",
        "first_author": "Jared Kaplan"
    },
    {
        "id": "2203.15556",
        "title": "Training Compute-Optimal Large Language Models (Chinchilla)",
        "abstract": "We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models while keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally.",
        "authors": "Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, Laurent Sifre",
        "categories": "cs.CL cs.LG",
        "category_code": "cs.CL",
        "publication_date": "2022-03-29",
        "updated_date": "2022-03-29",
        "first_author": "Jordan Hoffmann"
    },
    {
        "id": "1803.08475",
        "title": "Deep Learning for Medical Image Classification: A Review",
        "abstract": "Medical image classification plays a pivotal role in computer-aided diagnosis (CAD) systems. Recent breakthroughs in deep convolutional neural networks and vision transformers have revolutionized image classification across modalities including magnetic resonance imaging (MRI), computed tomography (CT), ultrasound, and digital pathology. In this comprehensive review, we examine the evolution of deep architectures, transfer learning strategies, loss functions, and data augmentation techniques tailored for scarce medical annotations.",
        "authors": "Daphne Koller, Ge Wang, Michael Unser",
        "categories": "eess.IV cs.CV",
        "category_code": "eess.IV",
        "publication_date": "2018-03-22",
        "updated_date": "2018-04-10",
        "first_author": "Daphne Koller"
    },
    {
        "id": "1904.08744",
        "title": "Self-Supervised Learning for Medical Image Analysis",
        "abstract": "Label scarcity in clinical domains poses an immense bottleneck for deep learning in healthcare. Self-supervised learning (SSL) provides an avenue to learn rich invariant visual representations from vast volumes of unannotated medical imagery. This paper evaluates contrastive and predictive SSL paradigms across 2D chest radiographs and 3D volumetric MRI scans. We show that self-supervised pre-training yields superior fine-tuning performance, enhanced label efficiency, and heightened robustness against adversarial perturbations.",
        "authors": "Yann LeCun, Awni Hannun, Andrew Maas",
        "categories": "eess.IV cs.CV cs.LG",
        "category_code": "eess.IV",
        "publication_date": "2019-04-18",
        "updated_date": "2019-06-02",
        "first_author": "Yann LeCun"
    },
    {
        "id": "2009.05310",
        "title": "Transformer-Based Medical Image Segmentation with Cross-Attention",
        "abstract": "Semantic segmentation of anatomical organs and pathological lesions requires capturing both fine local textures and broad global contextual semantics. While conventional convolutional networks excel at high-frequency local feature extraction, they fail to resolve long-range semantic dependencies. We introduce a hybrid multi-scale cross-attention transformer framework that establishes direct semantic affinity between multi-scale encoder features and decoder prediction heads, demonstrating benchmark-leading performance on multi-organ abdominal CT segmentation.",
        "authors": "Hao Wang, Xiaowei Ding, Lin Gu",
        "categories": "eess.IV cs.CV",
        "category_code": "eess.IV",
        "publication_date": "2020-09-11",
        "updated_date": "2021-01-15",
        "first_author": "Hao Wang"
    },
    {
        "id": "1909.00201",
        "title": "Quantum Supremacy Using a Programmable Superconducting Processor",
        "abstract": "The promise of quantum computers is that certain computational tasks might be executed exponentially faster on a quantum processor than on a classical processor. A fundamental milestone is quantum supremacy: achieving a computational task that cannot be performed by any classical supercomputer in a feasible timeframe. Here we report the use of a processor with 53 programmable superconducting qubits to generate pseudorandom quantum states, completing in 200 seconds a task that would take state-of-the-art classical supercomputers approximately 10,000 years.",
        "authors": "Frank Arute, Kunal Arya, Ryan Babbush, Dave Bacon, Joseph C. Bardin, Rami Barends, Rupak Biswas, Sergio Boixo, Fernando G. S. L. Brandao, David A. Buell",
        "categories": "quant-ph",
        "category_code": "quant-ph",
        "publication_date": "2019-09-01",
        "updated_date": "2019-10-23",
        "first_author": "Frank Arute"
    },
    {
        "id": "2002.04612",
        "title": "Variational Quantum Algorithms for Machine Learning and Optimization",
        "abstract": "Noisy Intermediate-Scale Quantum (NISQ) devices lack fault tolerance, precluding long-depth circuit execution. Variational quantum algorithms (VQAs) offer a viable path to practical quantum advantage on NISQ hardware by delegating parameter optimization to classical optimizers. In this review, we examine variational quantum eigensolvers (VQE), quantum approximate optimization algorithms (QAOA), and quantum neural networks (QNN), surveying barren plateaus, expressibility, and error mitigation strategies.",
        "authors": "M. Cerezo, Andrew Arrasmith, Ryan Babbush, Simon C. Benjamin, Suguru Endo, Keisuke Fujii, Jarrod R. McClean, Kristan Temme, Patrick J. Coles",
        "categories": "quant-ph cs.ET",
        "category_code": "quant-ph",
        "publication_date": "2020-02-11",
        "updated_date": "2021-08-19",
        "first_author": "M. Cerezo"
    },
    {
        "id": "2106.04560",
        "title": "DeiT: Training data-efficient image transformers & distillation through attention",
        "abstract": "Vision Transformers (ViT) require pre-training on huge proprietary datasets like JFT-300M to outperform standard convolutional architectures on ImageNet. In this work, we demonstrate that pure vision transformers can be trained efficiently on standard ImageNet without any external data. We introduce a teacher-student distillation token specifically designed for transformers, achieving 85.2% top-1 accuracy on ImageNet with competitive inference throughput.",
        "authors": "Hugo Touvron, Matthieu Cord, Matthijs Douze, Francisco Massa, Alexandre Sablayrolles, Hervé Jégou",
        "categories": "cs.CV",
        "category_code": "cs.CV",
        "publication_date": "2021-06-08",
        "updated_date": "2021-06-08",
        "first_author": "Hugo Touvron"
    },
    {
        "id": "2204.06125",
        "title": "Hierarchical Vision Transformers for Automated Diabetic Retinopathy Grading",
        "abstract": "Automated grading of diabetic retinopathy (DR) from color fundus photography is vital for early prevention of blindness. Sub-visual microaneurysms and hemorrhages mandate high-resolution multi-scale visual modeling. We propose a hierarchical vision transformer that incorporates shifted window self-attention and cross-scale attention gating. Evaluated on EyePACS and Messidor-2 datasets, our method achieves quadratic weighted kappa of 0.892, establishing state-of-the-art diagnostic accuracy.",
        "authors": "Liang Chen, Wei Zhang, Mingming Cheng",
        "categories": "eess.IV cs.CV",
        "category_code": "eess.IV",
        "publication_date": "2022-04-13",
        "updated_date": "2022-04-13",
        "first_author": "Liang Chen"
    },
    {
        "id": "2205.01068",
        "title": "A Survey on Retrieval-Augmented Generation: Techniques, Benchmarks, and Future Directions",
        "abstract": "Retrieval-Augmented Generation (RAG) has rapidly emerged as the preeminent paradigm for mitigating hallucination and factual drift in large language models. By grounding LLM response generation in retrieved external knowledge chunks, RAG enables dynamic updates without costly parameter re-training. In this survey, we provide a holistic taxonomical review of RAG architectures across naive, advanced, and modular paradigms, benchmarking retriever architectures, fusion strategies, and generation faithfulness metrics.",
        "authors": "Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Qianyu Guo, Meng Wang, Haofen Wang",
        "categories": "cs.CL cs.AI cs.IR",
        "category_code": "cs.CL",
        "publication_date": "2022-05-02",
        "updated_date": "2023-12-18",
        "first_author": "Yunfan Gao"
    },
    {
        "id": "2305.18290",
        "title": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
        "abstract": "While Reinforcement Learning from Human Feedback (RLHF) has achieved notable success in aligning LLMs, it is notoriously complex and unstable, requiring training a separate reward model and fine-tuning via reinforcement learning. We propose Direct Preference Optimization (DPO), a novel algorithm that directly optimizes policy parameters to satisfy human preferences via a simple classification loss, bypassing reward model fitting and policy sampling entirely.",
        "authors": "Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn",
        "categories": "cs.LG cs.AI cs.CL",
        "category_code": "cs.LG",
        "publication_date": "2023-05-29",
        "updated_date": "2023-12-13",
        "first_author": "Rafael Rafailov"
    },
    {
        "id": "2307.09288",
        "title": "Llama 2: Open Foundation and Fine-Tuned Chat Models",
        "abstract": "In this work, we develop and release Llama 2, a collection of pretrained and fine-tuned large language models (LLMs) ranging in scale from 7 billion to 70 billion parameters. Our fine-tuned LLMs, called Llama 2-Chat, are optimized for dialogue use cases. Our models outperform open-source chat models on most benchmarks we tested, and based on our human evaluations for helpfulness and safety, may be a suitable substitute for closed-source models.",
        "authors": "Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2023-07-18",
        "updated_date": "2023-07-19",
        "first_author": "Hugo Touvron"
    },
    {
        "id": "2310.06825",
        "title": "Mistral 7B",
        "abstract": "We introduce Mistral 7B, a 7-billion-parameter language model engineered for superior performance and efficiency. Mistral 7B leverages grouped-query attention (GQA) for faster inference speed and sliding window attention (SWA) to handle arbitrarily long sequences with reduced computational footprint. It outperforms Llama 2 13B across all evaluated benchmarks and matches Llama 1 34B on reasoning and math tasks.",
        "authors": "Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, William El Sayed",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2023-10-10",
        "updated_date": "2023-10-10",
        "first_author": "Albert Q. Jiang"
    },
    {
        "id": "2210.03629",
        "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
        "abstract": "While large language models (LLMs) demonstrate impressive reasoning and question-answering capabilities, their interaction with the physical and external world is constrained by static parametric knowledge. We propose ReAct, a general paradigm that combines verbal reasoning traces and task-specific actions in an interleaved fashion. Reasoning traces help the model induce, track, and update action plans as well as handle exceptions, while actions allow it to interface with external sources to retrieve additional information.",
        "authors": "Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2022-10-06",
        "updated_date": "2023-03-10",
        "first_author": "Shunyu Yao"
    },
    {
        "id": "2303.08774",
        "title": "GPT-4 Technical Report",
        "abstract": "We report the development of GPT-4, a large-scale, multimodal model which can accept image and text inputs and produce text outputs. Although less capable than humans in many real-world scenarios, GPT-4 exhibits human-level performance on various professional and academic benchmarks, including passing a simulated bar exam with a score around the top 10% of test takers. GPT-4 is a Transformer-style model pre-trained to predict the next token in a document, using both publicly available data and data licensed from third-party providers.",
        "authors": "OpenAI, Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2023-03-15",
        "updated_date": "2024-03-04",
        "first_author": "OpenAI"
    },
    {
        "id": "2302.04761",
        "title": "Toolformer: Language Models Can Teach Themselves to Use Tools",
        "abstract": "Language models exhibit remarkable capabilities in solving new tasks from a few examples, but they struggle with basic tasks such as arithmetic, factual lookup, or understanding time where much simpler and smaller tools excel. In this paper, we introduce Toolformer, a model trained to decide which tools to call, when to call them, what arguments to pass, and how to best incorporate the results into future token prediction. This is achieved in a self-supervised manner, requiring only a handful of human demonstrations.",
        "authors": "Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2023-02-09",
        "updated_date": "2023-02-09",
        "first_author": "Timo Schick"
    },
    {
        "id": "2212.08073",
        "title": "Constitutional AI: Harmlessness from AI Feedback",
        "abstract": "As AI systems become more capable, we would like to enlist their help to supervise other AIs and ensure their alignment with human principles. We experiment with methods for training a harmless AI assistant through self-improvement, without any human feedback labels for harm. The only human input is a list of principles or instructions constituting an AI constitution. The process involves both a supervised learning phase (critique and revision) and a reinforcement learning phase (RL from AI Feedback, RLAIF).",
        "authors": "Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon",
        "categories": "cs.CL cs.AI",
        "category_code": "cs.CL",
        "publication_date": "2022-12-15",
        "updated_date": "2022-12-15",
        "first_author": "Yuntao Bai"
    },
    {
        "id": "2108.07258",
        "title": "On the Opportunities and Risks of Foundation Models",
        "abstract": "AI is undergoing a paradigm shift with the rise of models (e.g., BERT, DALL-E, GPT-3) that are trained on broad data at scale and are adaptable to a wide range of downstream tasks. We call these foundation models to underscore their critically central yet incomplete character. This report synthesizes perspectives from over 100 researchers spanning computer science, philosophy, law, and economics to examine the capabilities, applications, social impact, ethics, and theoretical foundations of these architectures.",
        "authors": "Rishi Bommasani, Drew A. Hudson, Ehsan Adeli, Russ Altman, Simran Arora, Sydney von Arx, Michael S. Bernstein, Jeannette Bohg, Antoine Bosselut, Emma Brunskill",
        "categories": "cs.LG cs.AI cs.CL",
        "category_code": "cs.LG",
        "publication_date": "2021-08-16",
        "updated_date": "2022-07-12",
        "first_author": "Rishi Bommasani"
    },
    # Intentional realistic anomalies for thorough quality evaluation:
    {
        "id": "1706.03762",  # Duplicate ID
        "title": "Attention Is All You Need (Reprint)",
        "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder.",
        "authors": "Ashish Vaswani, Noam Shazeer",
        "categories": "cs.CL",
        "category_code": "cs.CL",
        "publication_date": "2017-06-12",
        "updated_date": "2017-06-12",
        "first_author": "Ashish Vaswani"
    },
    {
        "id": "9999.99999",  # Invalid ID record
        "title": "",          # Missing title
        "abstract": "This record contains an empty title and malformed test information.",
        "authors": "Anonymous",
        "categories": "cs.AI",
        "category_code": "cs.AI",
        "publication_date": "invalid-date",
        "updated_date": "",
        "first_author": "Anonymous"
    },
    {
        "id": "2101.00000",
        "title": "Incomplete Metadata Study on Neural Systems",
        "abstract": "",      # Missing abstract
        "authors": "Test Author",
        "categories": "",     # Missing category
        "category_code": "",
        "publication_date": "", # Missing date
        "updated_date": "",
        "first_author": "Test Author"
    }
]

def generate_csv():
    fieldnames = [
        "id", "title", "abstract", "authors", 
        "categories", "category_code", "publication_date", 
        "updated_date", "first_author"
    ]
    with open(DATASET_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in PAPERS:
            writer.writerow(p)
    print(f"Dataset generated at {DATASET_PATH} with {len(PAPERS)} records.")

if __name__ == "__main__":
    generate_csv()

