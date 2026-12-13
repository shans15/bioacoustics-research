# Literature Review

## Disentangled Self-Supervised Representations for Marine Novelty Detection

**Author:** Sarthak Hans  
**Advisor:** Prof. Ali K. Ibrahim  
**Institution:** Florida Atlantic University  
**Date:** December 2026

---

## Abstract

This review surveys the technical background for a study investigating whether a self-supervised encoder trained to separate biological sound content from recording-condition characteristics can improve detection of previously unseen marine mammal sounds. We cover passive acoustic monitoring and its annotation bottleneck, contrastive self-supervised learning for audio, its application to bioacoustics, bioacoustic foundation models, disentangled representation learning, out-of-distribution and novelty detection, and domain shift in passive acoustic monitoring. We close by identifying the gap the current research fills.

---

## 1. Passive Acoustic Monitoring and the Annotation Bottleneck

Passive acoustic monitoring (PAM) deploys hydrophones and autonomous recording units to capture underwater soundscapes over days, months, or years without human intervention. Arrays of moored hydrophones, drifting sonobuoys, and cabled ocean observatories generate data volumes that far exceed what marine biologists can review manually. A single deployment may record thousands of hours of audio containing a mix of biological signals—whale calls, dolphin echolocation, fish choruses—alongside anthropogenic noise from vessels and abiotic sources such as rain and seismic activity.

The scale of modern PAM projects is illustrated by the DCLDE 2027 killer whale dataset [Palmer et al., 2025], which comprises recordings from 10 data providers spanning 23 locations across the northeast Pacific, covering approximately ten years (May 2013 to April 2023) and 1.6 TB of audio. The dataset contains over 225,000 bounding-box annotations covering three killer whale ecotypes (Resident, Bigg's/Transient, and Offshore — the Resident ecotype is annotated as three populations: Southern Resident, Northern Resident, and Southern Alaska Resident), humpback whale, Pacific white-sided dolphin, and undetermined biological sounds.

Annotation at this scale is infeasible by hand. Even trained analysts can review only a few hours of recording per hour of effort when detecting rare or ambiguous calls, and the costs grow further when multiple ecotypes must be distinguished. The practical result is that most PAM archives go unanalysed or are searched only for pre-specified target sounds using template-matching detectors.

The annotation bottleneck has two important consequences for machine learning. First, labelled examples are scarce relative to the total audio volume, motivating self-supervised pre-training. Second, and less often addressed, classifiers trained on labelled examples of *known* sounds cannot flag *unknown* ones. A hydrophone monitoring a shipping lane will occasionally record a rare deep-sea species or an unusual call type that falls outside the training distribution; a classifier trained only on the dominant species will assign such recordings high confidence for the nearest known class rather than flagging them as anomalies. Detecting these unknown or rare sounds—rather than classifying known ones—is the problem of *novelty detection*, and it is the central evaluation task of the current study.

The killer whale context adds further difficulty. The three ecotypes of *Orcinus orca* present in the DCLDE 2027 dataset—Resident, Bigg's/Transient, and Offshore—produce acoustically distinct calls, but their recordings were collected across a decade at heterogeneous sites by independent research groups using different hydrophone models, gain settings, and sampling rates (ranging from 16 to 256 kHz across providers). These differences in recording conditions constitute a form of domain shift that is confounded with the biological signal: a model trained at one site may learn site-specific spectral characteristics as much as it learns killer whale vocalisations.

---

## 2. Self-Supervised Learning for Audio

### 2.1 Motivation

The practical constraint driving interest in self-supervised learning (SSL) for audio is straightforward: unlabelled audio is orders of magnitude more plentiful than labelled audio. Building large annotated datasets is expensive, time-consuming, and requires domain expertise; learning useful representations from raw recordings without labels would substantially reduce this burden.

The goal of SSL pre-training is to produce a feature extractor that organises the representation space such that semantically similar inputs are nearby and dissimilar inputs are far apart, without requiring class labels during training. A downstream classifier or anomaly detector can then be built on top of these pre-trained representations with far fewer labelled examples than training from scratch would require.

### 2.2 SimCLR

Chen et al. [2020] introduced SimCLR, a simple and widely adopted framework for contrastive SSL of visual representations that has been extensively adapted for audio. The core idea is to create two *views* of the same input by applying stochastic data augmentations (random cropping, colour jitter, and Gaussian blur in the original vision setting), encode both views with a shared backbone followed by a projection MLP, and then minimise the NT-Xent (normalised temperature-scaled cross-entropy) contrastive loss. The loss encourages the representations of augmented views of the same example (the *positive pair*) to be close, and representations of different examples in the batch (*negatives*) to be far apart. Chen et al. showed that the choice of augmentation strategy critically determines what invariances the encoder learns.

A key theoretical property of contrastive objectives was formalised by Wang and Isola [2020], who identified two geometric desiderata for learned representations: *alignment* (positive pairs should map to nearby points) and *uniformity* (the marginal distribution of embeddings should be approximately uniform on the unit hypersphere, maximising information content). These properties provide a principled way to diagnose representation collapse—a failure mode in which all inputs map to the same embedding—and to compare learning algorithms.

### 2.3 COLA

Saeed et al. [2021] adapted contrastive learning to general-purpose audio representations in the COLA framework. Rather than using augmented views of a clip as positive pairs, COLA uses *temporally adjacent segments from the same recording*: the intuition is that two segments close in time share the same recording environment and soundscape context, making them naturally similar in a way that is relevant for audio tasks. COLA uses a bilinear similarity function rather than cosine similarity, and was pre-trained on AudioSet, achieving strong performance across nine diverse audio classification tasks spanning speech, music, animal sounds, and acoustic scenes.

The temporal-positive strategy in COLA is directly relevant to PAM: adjacent segments from the same hydrophone deployment share recording conditions (site noise floor, hydrophone gain, background biological activity), which can be either a useful invariance or an unwanted confound depending on the downstream task.

### 2.4 Alternative Paradigms

Contrastive objectives are not the only approach to audio SSL. wav2vec 2.0 [Baevski et al., 2020] uses a masked-prediction objective with a contrastive loss over quantised audio representations and has become dominant in speech, while AudioMAE [Huang et al., 2022] extends masked image modelling to spectrograms. These approaches tend to focus on speech or music; their application to bioacoustics remains limited compared to contrastive methods.

### 2.5 A Shared Limitation

A common limitation across all single-embedding SSL approaches—SimCLR, COLA, and masked prediction alike—is that the representation conflates the acoustic content of a sound event with the conditions under which it was recorded. A single embedding dimension must simultaneously encode species identity, call type, recording site, hydrophone response, and ambient noise characteristics. When the downstream task is cross-site generalisation or novelty detection under site shift, this conflation is a fundamental problem: the model cannot distinguish between "this sounds novel because it is a new species" and "this sounds novel because it was recorded at a new site with a different noise floor."

---

## 3. Self-Supervised Learning for Bioacoustics and PAM

### 3.1 PAM-SimCLR

The most directly related prior work is by Acs, Ibrahim, Zhuang, and Chérubin [2026], who developed a contrastive learning framework for passive acoustic monitoring of marine soundscapes. Rather than relying on dense manual annotations, their method applies multi-positive contrastive objectives—using a teacher-student network and acoustic-specific data augmentations—to organise unlabelled hydrophone recordings from Caribbean reef spawning sites. Applied to recordings from multiple geographic locations, the framework produced more internally coherent acoustic clusters than classical cepstral features, variational autoencoders, or supervised classifiers, and enabled discovery-driven analysis of complex marine soundscapes.

This work establishes two things relevant to the current project. First, contrastive SSL pre-training transfers usefully to PAM data without dense labels, outperforming MFCC-based features, VAE+GMM, and vanilla SimCLR on cluster quality. Second, the framework can identify recurring acoustic signatures across geographic sites. What it does not address is whether recording-condition variation (between hydrophone deployments) is modelled explicitly or simply absorbed into the representation alongside biological variation. It also does not compare against bioacoustic foundation models such as Perch. The current study uses the same vanilla SimCLR as one of its baselines; the DIS extends the comparison to killer whales (DCLDE 2027), introduces Perch as an additional baseline, and adds the disentangled encoder as a new comparator.

### 3.2 Broader Bioacoustic SSL

Contrastive pre-training has been applied to birdsong detection as well. Moummad et al. [2024] address the domain shift between focal recordings (clean, close-range recordings of target species) and passive acoustic monitoring soundscapes (distant, noisy, multi-species). They introduce ProtoCLR, a supervised contrastive framework that enforces domain invariance across same-class examples from different recording domains by comparing examples to class prototypes rather than performing all-pairs comparisons. Applied to few-shot bird sound classification, ProtoCLR outperforms the standard supervised contrastive loss.

The domain shift that ProtoCLR targets—focal vs. PAM—is conceptually similar to but different from the inter-hydrophone site shift addressed in this study. ProtoCLR requires class labels for the invariance objective; the current work operates in a purely self-supervised setting.

---

## 4. Bioacoustic Foundation Models

### 4.1 Perch 2.0

Google DeepMind's Perch 2.0 [van Merriënboer et al., 2025] is a large-scale bioacoustic foundation model pretrained on a large multi-taxa corpus of bird, mammal, amphibian, and insect recordings. [CITE NEEDED: VERIFY — "over 1.5 million recordings spanning approximately 15,000 species" is widely cited but was not found in the paper abstract; check §Dataset in arXiv:2508.04665 before retaining these numbers.] The model uses self-distillation with a prototype-learning classifier and a source-prediction training criterion. It produces 1,536-dimensional embeddings that achieve state-of-the-art performance on the BirdSet and BEANS benchmarks, and—perhaps surprisingly—outperforms specialised marine models on marine transfer learning tasks despite having almost no marine training data in its pre-training set.

Perch 2.0 is one of the three baselines evaluated in this study. Its strong performance on cross-domain marine transfer raises an important question: if a foundation model trained on birds already transfers well to killer whale sounds, does specialised SSL pre-training on the target domain add anything? Measuring this gap is a core contribution of the current work.

### 4.2 BirdNET

Kahl et al. [2021] introduced BirdNET, a deep convolutional network derived from ResNet, trained to identify 984 bird species from Europe and North America. BirdNET demonstrated that supervised deep learning on large-scale bird sound data can produce robust detectors deployable in real monitoring contexts. It differs from Perch 2.0 in using a fully supervised training paradigm and in focusing on bird species identification rather than general bioacoustic embedding. Both BirdNET and Perch represent the class of models trained primarily on terrestrial birds; the degree to which their representations transfer to marine mammal acoustics is an open empirical question.

### 4.3 Limitations of Foundation Models for PAM

Foundation models such as Perch 2.0 were designed with biodiversity monitoring of terrestrial vocalising animals as the primary use case. Marine mammal calls differ from bird vocalisations in several respects: they span lower frequencies (killer whale repertoire extends from under 1 kHz to above 20 kHz, with high-energy content below 8 kHz), occur in an acoustically distinct medium with different propagation characteristics, and are recorded with hydrophones whose frequency response and sensitivity profiles differ substantially from aerial microphones. Moreover, foundation model embeddings are fixed after pre-training; they cannot adapt to site-specific noise characteristics without fine-tuning on labelled marine data, which may not be available for a held-out deployment.

---

## 5. Disentangled Representation Learning

### 5.1 Motivation

The goal of disentangled representation learning is to separate an observation into independent factors of variation, each represented in a distinct part of the embedding space. Applied to audio, this means learning one part of the embedding that captures *what produced the sound* (source identity, call type) independently of *how the sound was recorded* (room acoustics, microphone, gain, background noise).

Disentanglement is valuable for PAM novelty detection because it allows the system to flag a sound as acoustically novel based on biological content alone, even if the recording conditions at the detection site are different from any site in the training set. Without disentanglement, a standard SSL encoder conflates content and conditions; a sound recorded at a new site with a different noise floor may appear novel simply because the site is new, inflating false-positive novelty scores.

### 5.2 CDPAM

The direct methodological ancestor of the current study's approach is CDPAM [Manocha et al., 2021], which introduced contrastive learning with multi-dimensional representations for perceptual audio similarity. CDPAM extends the earlier DPAM metric by splitting the encoder output into a *content* subspace and an *acoustic* (recording-conditions) subspace, each trained with a different contrastive objective on label-free audio pairs; human perceptual judgments are used only at the fine-tuning stage. The key insight is that applying different positive-pair rules to different parts of the embedding causes each subspace to specialise for a different aspect of audio similarity.

The current study adapts this split directly to the PAM setting. Rather than optimising for perceptual similarity, two contrastive objectives are applied to two non-overlapping parts of a shared encoder's output: a *biology head* (h_bio, 256 dimensions) trained so that two independent augmented views of the same 5-second window form a positive pair (learning acoustic content invariant to recording conditions), and a *site head* (h_site, 256 dimensions) trained so that two different events from the same deployment form a positive pair (learning recording-condition characteristics shared across events at the same site). The content/acoustic split in CDPAM maps directly to biology/site here; the difference is that the signal defining "recording conditions" is deployment identity — a free piece of recording metadata — rather than human perceptual judgments.

### 5.3 Other Disentanglement Approaches

Beta-variational autoencoders (beta-VAE) [Higgins et al., 2017] encourage disentanglement in latent representations by increasing the weight on the KL divergence term, but do not provide explicit control over which factors are separated. Domain-adversarial neural networks [Ganin et al., 2016] remove domain-specific features by training a domain classifier adversarially, but require labelled domain membership. The contrastive approach used in CDPAM and in this study does not require class labels or a generative model; the site signal used to form h_site positive pairs is deployment identity, a free piece of recording metadata rather than a manually assigned domain annotation. This makes the approach more scalable to the multi-site PAM setting, where deployment IDs are always available but species labels are not.

---

## 6. Out-of-Distribution Detection and Novelty Scoring

### 6.1 Problem Formulation

An out-of-distribution (OOD) detector takes a trained encoder and a test example, and assigns a novelty score indicating how different the test example is from the training distribution. At evaluation, the AUROC (area under the receiver operating characteristic curve) summarises the detector's ability to separate held-out novel examples from known-class examples across all possible thresholds, and FPR@95TPR reports the false-positive rate when the true-positive rate is fixed at 95%.

OOD detection differs from classification: the goal is not to assign the correct class label but to flag examples that do not belong to any known class. This distinction matters for PAM, where the most scientifically interesting events—a rare deep-diver, an unusual call type, a species new to the survey area—are precisely those that fall outside the training distribution.

### 6.2 Max-Softmax Baseline

Hendrycks and Gimpel [2017] proposed a simple and widely used baseline: the maximum class probability from a softmax classifier. The intuition is that correctly classified in-distribution examples tend to have high maximum softmax probability, while misclassified and OOD examples tend to have more diffuse distributions. Despite its simplicity, this baseline remains competitive across image classification, NLP, and speech tasks, and is used as a lower bound in OOD detection benchmarks.

### 6.3 Mahalanobis Distance

Lee et al. [2018] proposed computing confidence scores based on the Mahalanobis distance from the test representation to the nearest class-conditional Gaussian fitted to the training data at multiple layers of the network. This method models the within-class covariance structure of representations and achieves strong performance on both OOD and adversarial detection tasks. A key advantage over max-softmax is that it uses feature-space geometry rather than classifier logits, making it applicable to self-supervised encoders that do not output class probabilities.

### 6.4 kNN Distance

Sun et al. [2022] proposed using the distance to the k-th nearest neighbour in the feature space of a pre-trained encoder as the novelty score. The method is non-parametric—it makes no assumptions about the shape of the in-distribution feature manifold—and computationally efficient at test time. Sun et al. showed that on ImageNet-1k, kNN-distance outperforms parametric alternatives including the Mahalanobis score. The non-parametric property is particularly desirable in the low-data PAM setting, where the number of training examples per species may be too small to reliably estimate a full covariance matrix. This study uses kNN distance (with k=20) as its primary novelty score.

---

## 7. Domain and Recorder Shift in Passive Acoustic Monitoring

Passive acoustic monitoring data exhibits a distinctive form of domain shift that differs from the covariate shift commonly studied in computer vision: the signal-corrupting transformation is not simply a change in lighting or image style, but a compound effect of hydrophone sensitivity curves, site-specific ambient noise spectra, biological activity in the background, and instrument gain settings. These effects can be large enough to shift the distribution of a species' call in the feature space by more than the within-species variability.

Spadon et al. [2026] quantified this problem empirically using over 900,000 PAM recordings. They show that random-window cross-validation substantially overstates transfer performance: a model achieving 0.661 ROC-AUC under random validation drops to 0.612 under station-grouped validation (where all windows from a deployment are held out together). This gap arises because neighbouring windows from the same hydrophone share correlated spectral characteristics that make cross-validation leaky if splits are not grouped by deployment. Their analysis identifies significant confounding across locations, seasons, and equipment types.

The current study applies deployment-grouped splits throughout to avoid this form of leakage. No window from a held-out deployment appears in the training set, and the held-out provider (UAF_NGOS) is excluded from training entirely to test cross-site generalisation. The shared bandwidth of 8 kHz—chosen because the DFO CRP provider, which contributes 76% of annotations, records at 16 kHz (8 kHz usable)—is a direct consequence of the need to include all providers despite their heterogeneous equipment.

Moummad et al. [2024] address a related but distinct domain shift in bird sound monitoring: the shift between clean, focal recordings of target species and the noisier, more complex soundscapes captured by passive monitoring equipment. Their finding that explicitly enforcing domain invariance across same-class examples from different recording conditions improves few-shot classification performance provides further motivation for the disentanglement approach taken here. The key difference is that their method requires class labels for the invariance objective; the current study operates entirely without class labels during pre-training.

---

## 8. Gap and Contribution

PAM-SimCLR [Acs et al., 2026] demonstrated that contrastive SSL pre-training improves sound source discovery in marine soundscapes, but did not explicitly model the recorder and site variation that causes domain shift across hydrophone deployments, did not evaluate against bioacoustic foundation models such as Perch, and used a different ecosystem and an earlier challenge dataset. Perch 2.0 [van Merriënboer et al., 2025] provides strong cross-domain embeddings but is a fixed pre-trained model that does not adapt to site-specific recording conditions or model disentanglement between biological content and recording artefacts. No prior work has evaluated whether disentangled SSL representations—with one head explicitly trained to encode biological content independent of recording conditions and a second head trained to encode recording conditions—improve novelty detection of unseen killer whale ecotypes under site shift.

This study addresses that gap. Using the DCLDE 2027 dataset [Palmer et al., 2025], we build a benchmark for multi-site marine novelty detection: a frozen window table with deployment-grouped splits, hidden classes (KW_OKW and UndBio), and a held-out provider (UAF_NGOS). Against this benchmark we evaluate Perch 2.0, a supervised ResNet18 baseline, a standard SimCLR encoder, and a two-head disentangled encoder (h_bio / h_site), all through the same evaluation pipeline with the same metrics. The benchmark itself is a reusable contribution independent of whether the disentangled encoder outperforms the baselines.

---

## References

Full BibTeX entries are in `manuscript/refs.bib`. Key references cited above:

- Acs, R., Ibrahim, A., Zhuang, H., & Chérubin, L.M. (2026). PLOS Computational Biology. DOI: 10.1371/journal.pcbi.1014005
- Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. NeurIPS. arXiv: 2006.11477
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). ICML. arXiv: 2002.05709
- Ganin, Y., et al. (2016). Domain-Adversarial Training of Neural Networks. JMLR 17(59):1–35. arXiv: 1505.07818
- Hendrycks, D., & Gimpel, K. (2017). ICLR. arXiv: 1610.02136
- Higgins, I., et al. (2017). beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. ICLR. OpenReview: Sy2fzU9gl
- Kahl, S., Wood, C.M., Eibl, M., & Klinck, H. (2021). Ecological Informatics 61:101236. DOI: 10.1016/j.ecoinf.2021.101236
- Lee, K., Lee, K., Lee, H., & Shin, J. (2018). NeurIPS. PDF: proceedings.neurips.cc/paper/2018/file/abdeb6f575ac5c6676b747bca8d09cc2-Paper.pdf
- Manocha, P., Jin, Z., Zhang, R., & Finkelstein, A. (2021). ICASSP 2021. arXiv: 2102.05109
- Moummad, I., Serizel, R., Benetos, E., & Farrugia, N. (2024). arXiv: 2409.08589
- Palmer, K.J. et al. (2025). Scientific Data 12(1):1137. DOI: 10.1038/s41597-025-05281-5
- Saeed, A., Grangier, D., & Zeghidour, N. (2021). ICASSP. DOI: 10.1109/ICASSP39728.2021.9413528
- Spadon, G., Renaud, W., & Aravindan, P. (2026). arXiv: 2609.26125
- Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). ICML. arXiv: 2204.06507
- van Merriënboer, B., Dumoulin, V., Hamer, J., Harrell, L., Burns, A., & Denton, T. (2025). arXiv: 2508.04665
- Wang, T., & Isola, P. (2020). ICML. ICML Poster: icml.cc/virtual/2020/poster/6657

- Huang, P.-Y., Xu, H., Li, J., Baevski, A., Auli, M., Galuba, W., Metze, F., & Feichtenhofer, C. (2022). Masked Autoencoders that Listen. NeurIPS. arXiv: 2207.06405

**Coverage gaps flagged by review (not yet incorporated; see CALLOUTS.md C-023 through C-028):**
CSI (Tack et al., NeurIPS 2020), SSD (Sehwag et al., ICLR 2021), near/far OOD framing (Winkens et al. 2020),
Locatello et al. ICML 2019 (arXiv:1811.12359), AVES (Hagiwara ICASSP 2023), ORCA-SPOT (Bergler 2019),
Stowell 2022 bioacoustics roadmap, DCASE anomalous sound detection, speaker channel compensation (Dehak 2011),
BYOL-A (Niizumi 2021).
