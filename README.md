# Prashnottara – Multimodal Retrieval and Question Answering for Handwritten Notes

**An AI-powered handwritten document understanding system using visual document embeddings, multi-vector retrieval and vision-language models.**

<p align="center">
  <img src="assets/ui-workspace-document.jpeg" alt="Prashnottara Workspace" width="850"/>
</p>

## 1. Overview

Handwritten notes remain one of the most commonly used ways of recording and organizing information. However, retrieving a specific piece of information from handwritten documents can be surprisingly difficult, especially when the notes contain a mixture of paragraphs, mathematical equations, diagrams, tables, chemical notations and annotations.

Traditional document search systems generally rely on Optical Character Recognition (OCR) to convert document images into machine-readable text. While this approach works reasonably well for clean, printed documents, it becomes less reliable when dealing with irregular handwriting, complex mathematical expressions, overlapping annotations and visually connected content.

An additional problem is that converting an entire page into a sequence of text can discard important spatial information. For example, the relationship between an equation and the diagram beside it may not be preserved in a conventional text representation.

**Prashnottara addresses this problem through visual document retrieval and multimodal question answering.**

Instead of depending entirely on text transcription, the system represents handwritten pages as visual multi-vector embeddings. When a user submits a natural-language question, the system retrieves the most relevant pages and passes their original images to a Vision-Language Model (VLM), which interprets the visual evidence and generates a contextual answer.

The project combines:

- Computer vision and handwritten-page preprocessing.
- Multimodal visual document representation.
- ColQwen2-based multi-vector embedding generation.
- Similarity-based document retrieval.
- Vision-Language Model-based question answering.
- Quantitative retrieval evaluation and statistical analysis.
- A web application for interacting with handwritten documents.

## 2. Problem Statement

The project focuses on five major challenges in handwritten document understanding:

1. **Irregular handwriting:** Handwritten content varies in writing style, spacing, stroke thickness and character alignment, making conventional OCR unreliable.
2. **Mixed document content:** A single page can contain text, equations, tables, diagrams, symbols and handwritten annotations.
3. **Loss of spatial context:** Text extraction often fails to preserve the relationship between different visual elements on a page.
4. **Image quality variations:** Camera-captured notes may contain blur, noise, skew, shadows, perspective distortion and uneven illumination.
5. **Inefficient information retrieval:** Finding the page that contains an answer requires manually examining large collections of notes.

The objective was to develop a system capable of retrieving relevant handwritten pages directly from natural-language queries and using their visual content as evidence for answer generation.

## 3. Dataset

The project uses the **ICDAR 2025 Handwritten Notes Understanding Challenge dataset**, hosted by NoTeS-Bank.

The dataset contains handwritten document pages with different types of content, including mathematical expressions, diagrams, chemical notations, text and annotations.

| Dataset attribute | Details |
|---|---:|
| Training images | 1,554 |
| Test images | 389 |
| Document/topic categories | 28 |
| Processed page representations in retrieval index | 1,942 |
| Evaluation queries | 50 |

The retrieval experiment uses 1,942 processed page representations. The report records a one-image discrepancy between the sum of the reported training and test counts (1,943) and the indexed representation count (1,942). The reason for this discrepancy was not established in the available experiment records.

### Why this dataset?

Unlike conventional printed-document datasets, handwritten notes contain irregular visual structures and a combination of textual and non-textual information.

This makes the dataset suitable for investigating whether visual document representations can retrieve useful information without requiring every page to be accurately transcribed beforehand.

## 4. System Architecture

The system follows two interconnected workflows:

1. **Offline document indexing:** Handwritten pages are prepared, enhanced, encoded into visual representations and stored for retrieval.
2. **Online query processing:** A natural-language question is encoded, compared against the indexed page representations, and used to retrieve relevant pages for answer generation.

### Overall workflow

```text
                 HANDWRITTEN DOCUMENTS
                          |
                          v
                 Page Detection
                          |
                          v
                Image Preprocessing
                          |
          +---------------+---------------+
          |               |               |
       Denoising       Deblurring    Contrast Enhancement
          |               |               |
          +---------------+---------------+
                          |
                          v
                  Image Normalization
                          |
                          v
                  ColQwen2 Encoding
                          |
                          v
              Multi-vector Representations
                          |
                          v
                 Embedding Storage
                          |
                          |
USER QUESTION             |
      |                   |
      v                   |
  Query Encoding          |
      |                   |
      v                   |
  Similarity Matching <---+
      |
      v
  Ranked Page Retrieval
      |
      v
  Top-5 Relevant Pages
      |
      v
  Vision-Language Model
      |
      v
  Contextual Answer
```

The architecture separates retrieval from answer generation. This is important because identifying a relevant page and correctly interpreting its content are two different tasks.

## 5. Image Preprocessing and Page Preparation

Before generating embeddings, handwritten document images need to be prepared so that unwanted image variations do not interfere with visual representation.

The preprocessing pipeline focuses on improving page quality while preserving the original handwriting, equations, diagrams and other important visual details.

### 5.1 Page Detection and Extraction

The first stage identifies the handwritten page and separates it from unnecessary surroundings.

Camera-captured images may contain desks, fingers, shadows, page borders and other background objects. Removing these irrelevant regions helps the downstream visual encoder focus on the actual document.

### 5.2 Orientation and Geometric Correction

Document images may be captured at different angles or orientations.

The page preparation workflow includes:

- Rotation and orientation correction.
- Deskewing to correct tilted writing.
- Perspective correction to handle non-uniform page geometry.
- Image normalization to improve consistency.

These operations help align the page content into a more consistent representation.

### 5.3 Denoising

Denoising reduces unwanted pixel-level variations introduced during image capture or scanning.

The objective is to suppress irrelevant noise without removing thin handwritten strokes, punctuation marks, mathematical symbols or faint annotations.

### 5.4 Deblurring

Blur can cause neighbouring handwritten strokes to merge, making individual characters and symbols difficult to distinguish.

The deblurring stage aims to improve stroke visibility and preserve the details required for downstream visual processing.

It is important to note that enhancement cannot recover information that was never captured in the original image.

### 5.5 Contrast Enhancement

Contrast enhancement improves the visual separation between handwritten content and the paper background.

This is particularly useful for:

- Faint pencil markings.
- Uneven lighting.
- Shadowed document regions.
- Low-contrast handwriting.

The objective is to make the document more readable without suppressing lighter strokes or altering diagrams and equations.

**The overall objective of preprocessing is not to convert the handwritten page into text, but to produce a cleaner visual representation while retaining its original structure.**

## 6. Visual Document Embeddings Using ColQwen2

One of the central components of this project is the use of **ColQwen2 for visual document retrieval**.

Conventional retrieval systems often convert a document into text and generate a single vector representation. However, this can be limiting when the document contains complex visual information.

ColQwen2 follows the visual retrieval approach introduced by the ColPali family of models. It uses a Qwen2-VL backbone to represent document pages and natural-language queries using multiple vectors.

### 6.1 Why ColQwen2?

A handwritten page cannot always be adequately represented by a single global vector.

Consider a page containing:

- A paragraph explaining a concept.
- A mathematical equation.
- A diagram illustrating the concept.
- An annotation connecting the two.

A query may refer to only one small portion of this page.

A multi-vector representation retains multiple local visual descriptors rather than compressing the entire page into one representation. This allows different parts of the document to contribute to the relevance score.

The approach is particularly useful for documents where spatial layout and visual relationships are important.

### 6.2 Multi-vector Representation

ColQwen2 generates a set of visual token embeddings for each document page.

Conceptually, a page can be represented as:

\[
D = \{d_1,d_2,\ldots,d_m\}
\]

Similarly, a natural-language query is represented as:

\[
Q = \{q_1,q_2,\ldots,q_n\}
\]

Here:

- \(D\) represents the visual embeddings of a document page.
- \(Q\) represents the embeddings of the user query.
- Each vector captures a different feature or part of the representation.

Unlike a single-vector approach, the model can compare different query features against different visual regions of the document.

### 6.3 Late Interaction and Similarity Scoring

ColQwen2 uses a late-interaction retrieval approach.

Rather than calculating similarity between only two global vectors, the model compares the query and document representations at a finer granularity.

A simplified MaxSim scoring formulation is:

\[
S(Q,D)=
\sum_{i=1}^{n}
\max_{1\leq j\leq m}
(q_i \cdot d_j)
\]

The idea is that each query vector finds its strongest matching document vector, and these matching scores are aggregated into an overall relevance score.

This allows a question to match a specific region of a page even when the rest of the page contains unrelated material.

The resulting document scores are used to rank the indexed pages.

### 6.4 Embedding Generation and Index Organization

The ColQwen2 implementation was carried out in Google Colab.

The document pages were processed and encoded individually, with their multi-vector representations retained at page level.

The implementation organized the embeddings into shards to make large-scale processing and storage more manageable.

The recorded indexing configuration included:

| Configuration | Value |
|---|---:|
| Processed pages | 1,942 |
| Batch size | 8 |
| Shard size | 100 |
| Number of shards | 20 |
| Pages in the first 19 shards | 100 each |
| Pages in the final shard | 42 |
| Embedding dimension | 128 |

The final shard organization was:

\[
19 \times 100 + 42 = 1,942
\]

Since the number of visual tokens can vary between pages, the multi-vector embeddings were retained as individual page-level representations instead of being concatenated into one fixed-size tensor.

The generated embeddings and corresponding page paths were verified to ensure that all 1,942 indexed representations could be associated with their source pages.

This page-level organization is important because retrieval results must be mapped back to the correct handwritten images before they can be passed to the answer-generation model.

## 7. Query Processing and Retrieval

Once the document pages have been indexed, the system can process natural-language questions.

### 7.1 Query Embedding

A user submits a question in natural language.

The question is encoded using ColQwen2's query representation pathway. This produces a multi-vector query representation compatible with the indexed document representations.

The query is then compared against the stored page embeddings.

### 7.2 Similarity-Based Retrieval

The retrieval stage calculates relevance scores between the query and the indexed pages.

The pages are ranked according to their similarity scores, with higher-scoring pages considered more relevant.

### 7.3 Top-K Retrieval

The system retrieves the five highest-ranked pages.

Top-5 retrieval was selected as a balance between retrieving sufficient evidence and limiting the number of images passed to the downstream VLM.

A larger candidate set may increase the probability of retrieving the correct page, but it also increases the amount of visual evidence the answer-generation model must examine.

The top-five pages therefore form the evidence set for the next stage.

## 8. Vision-Language Model-Based Question Answering

Retrieval alone does not provide a complete answer to the user.

It only identifies which pages are most likely to contain the required information.

The next stage uses a Vision-Language Model to interpret the retrieved images.

The original question and the top-five retrieved page images are supplied to a Qwen-based VLM.

The model examines the visual content of the pages and generates a natural-language response using the retrieved evidence.

This approach allows the model to interpret:

- Handwritten explanations.
- Mathematical expressions.
- Diagrams and figures.
- Tables and structured information.
- Relationships between different elements on a page.

### Why separate retrieval and answer generation?

The two models have different responsibilities:

| Component | Responsibility |
|---|---|
| ColQwen2 | Identifies and ranks relevant handwritten pages |
| Vision-Language Model | Interprets the retrieved page images and generates an answer |

This separation also makes it possible to evaluate retrieval performance independently of answer-generation quality.

Importantly, a relevant page being retrieved does not automatically mean that the final answer is correct. Answer correctness requires a separate evaluation.

## 9. Document Structure Understanding – Extended Architecture

An additional aspect of the proposed architecture is the preservation of document structure.

Handwritten notes often do not follow a strict reading order. A diagram may be connected to an explanation elsewhere on the page, and annotations may appear in the margins.

The extended structural-understanding pipeline considers the following modules:

1. **Layout Detection:** Identifies different regions within a document page.
2. **Region Classification:** Classifies regions according to their content.
3. **Element Segmentation:** Separates text blocks, formulas, tables and diagrams.
4. **Content Extraction:** Applies appropriate extraction methods to textual, mathematical and visual elements.
5. **Reading-Order Prediction:** Determines the logical order of content regions.
6. **Relationship Extraction:** Identifies relationships between elements, such as a formula and its explanation or a diagram and an annotation.

These components are part of the broader proposed architecture. Independent quantitative benchmark results for these modules were not established in the reported experiments.

## 10. Experimental Setup and Evaluation Methodology

Retrieval quality was evaluated using a manually defined set of 50 natural-language queries against an index containing 1,942 processed handwritten pages.

Each query was associated with one ground-truth page.

The system generated a ranked list of candidate pages, and the position of the ground-truth page was used to evaluate retrieval performance.

Two separate evaluation approaches were used:

- Ranking-based retrieval evaluation.
- Binary query-page relevance classification.

These approaches measure different aspects of system performance and should not be interpreted interchangeably.

### 10.1 Ranking-Based Evaluation

Three primary metrics were used.

**Recall@1**

Recall@1 measures the percentage of queries for which the correct page appears as the first retrieved result.

\[
Recall@1 = \frac{N_1}{N}\times100
\]

Where:

- \(N_1\) = Number of queries with the correct page at rank 1.
- \(N\) = Total number of evaluation queries.

For this experiment:

\[
Recall@1=\frac{26}{50}\times100=52\%
\]

**Recall@5**

Recall@5 measures the percentage of queries for which the correct page appears anywhere within the first five retrieved results.

\[
Recall@5 = \frac{N_5}{N}\times100
\]

For this experiment:

\[
Recall@5=\frac{42}{50}\times100=84\%
\]

**Mean Reciprocal Rank (MRR)**

MRR evaluates not only whether the correct page was retrieved but also how highly it was ranked.

\[
MRR=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
\]

If the correct page is ranked first, its reciprocal-rank contribution is 1. If it is ranked second, the contribution is 0.5. If it is not retrieved, the contribution is 0.

The measured MRR was:

\[
MRR=0.6640
\]

### 10.2 Ranking Results

| Retrieval metric | Result |
|---|---:|
| Recall@1 | 52.00% |
| Recall@2 | 76.00% |
| Recall@3 | 82.00% |
| Recall@5 | 84.00% |
| MRR | 0.6640 |

The ground-truth ranking distribution was:

| Ground-truth rank | Number of queries |
|---|---:|
| Rank 1 | 26 |
| Rank 2 | 12 |
| Rank 3 | 3 |
| Rank 4 | 0 |
| Rank 5 | 1 |
| Not retrieved in Top-5 | 8 |
| **Total** | **50** |

### 10.3 Interpretation of Ranking Results

The system retrieved the correct page as its first result for 26 out of 50 queries.

When the retrieval depth was increased to five pages, the number of successfully retrieved ground-truth pages increased to 42.

This represents a 32-percentage-point improvement between Recall@1 and Recall@5.

The improvement indicates that the correct page was often present among the candidates but was not always assigned the highest similarity score.

The recall progression also shows diminishing gains as the number of retrieved candidates increases:

- Increasing K from 1 to 2 improved recall by 24 percentage points.
- Increasing K from 2 to 3 improved recall by 6 percentage points.
- Increasing K from 3 to 5 improved recall by another 2 percentage points.

This supports the use of top-five retrieval as a reasonable candidate-selection strategy for the downstream VLM.

However, higher Recall@5 does not guarantee that the generated answer is correct. It only establishes that the relevant page was available within the retrieved evidence set.

## 11. Binary Relevance Classification Analysis

In addition to ranking-based evaluation, a separate binary relevance analysis was performed across the query-page pairs.

With 50 queries and 1,942 indexed pages:

\[
50 \times 1942 = 97,100
\]

This produced 97,100 query-page pairs.

The relevance evaluation considered whether a query-page pair was relevant or irrelevant.

The reported confusion matrix was:

| | Predicted Relevant | Predicted Irrelevant |
|---|---:|---:|
| Actually Relevant | 42 (TP) | 8 (FN) |
| Actually Irrelevant | 208 (FP) | 96,842 (TN) |

Where:

- **True Positive (TP):** A relevant page was correctly retrieved.
- **False Positive (FP):** An irrelevant page was retrieved as relevant.
- **False Negative (FN):** A relevant page was missed.
- **True Negative (TN):** An irrelevant page was correctly rejected.

### 11.1 Evaluation Metrics

**Accuracy**

Measures the proportion of all query-page pairs classified correctly.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

\[
Accuracy=\frac{42+96842}{97100}\times100
=99.78\%
\]

**Precision**

Measures how many of the retrieved relevant predictions were actually relevant.

\[
Precision=\frac{TP}{TP+FP}\times100
\]

\[
Precision=\frac{42}{42+208}\times100
=16.80\%
\]

**Recall (Sensitivity)**

Measures the proportion of all relevant pages that were successfully retrieved.

\[
Recall=\frac{TP}{TP+FN}\times100
\]

\[
Recall=\frac{42}{42+8}\times100
=84.00\%
\]

**F1-Score**

The harmonic mean of precision and recall.

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

\[
F1=28.00\%
\]

**Specificity**

Measures the proportion of irrelevant pairs correctly identified as irrelevant.

\[
Specificity=\frac{TN}{TN+FP}\times100
\]

\[
Specificity=\frac{96842}{96842+208}\times100
=99.79\%
\]

**False Positive Rate**

\[
FPR=\frac{FP}{FP+TN}\times100
\]

\[
FPR=0.21\%
\]

**False Negative Rate**

\[
FNR=\frac{FN}{FN+TP}\times100
\]

\[
FNR=16.00\%
\]

### 11.2 Binary Evaluation Summary

| Metric | Result |
|---|---:|
| Accuracy | 99.78% |
| Precision | 16.80% |
| Recall | 84.00% |
| F1-score | 28.00% |
| Specificity | 99.79% |
| False Positive Rate | 0.21% |
| False Negative Rate | 16.00% |

### 11.3 Understanding the Results

One of the most important findings from this analysis is the effect of class imbalance.

Out of 97,100 query-page pairs, only 50 were labelled relevant, while 97,050 were labelled irrelevant.

Consequently, the high accuracy of 99.78% should not be interpreted as evidence of uniformly high retrieval quality.

The system correctly rejected a very large number of irrelevant pairs, resulting in high specificity. However, the precision of 16.80% indicates that many of the retrieved candidates were irrelevant.

The F1-score of 28.00% provides a more informative view of the balance between precision and recall.

This analysis highlights an important area for improvement: reducing false-positive retrievals while preserving the system's ability to identify relevant pages.

## 12. Visual Analysis and Result Interpretation

Several visualisations were prepared to understand retrieval behaviour beyond the aggregate metric values.

The analysis included:

**1. Ground-truth Rank Distribution**

A distribution of the positions at which the correct pages appeared across the 50 evaluation queries.

This helped identify whether the system consistently ranked relevant pages first or frequently placed them lower in the candidate list.

**2. Top-1 and Top-5 Retrieval Success**

A comparison of retrieval success at different candidate depths.

This made the improvement from 52% Recall@1 to 84% Recall@5 easier to interpret.

**3. Confusion Matrix**

A visual representation of the 97,100 query-page classification outcomes.

It highlighted the large number of true negatives alongside the false positives and false negatives.

**4. Precision@K Analysis**

Precision was examined as the retrieval depth increased, allowing the number of returned candidates to be considered alongside retrieval quality.

**5. Recall@K Analysis**

The increase in recall across different retrieval depths was examined to understand how many additional relevant pages were recovered by increasing K.

**6. Mean Similarity Scores Across Retrieval Ranks**

Similarity scores were analysed across retrieval positions to examine how relevance scores behaved as the rank decreased.

These visualisations helped connect the numerical evaluation to the actual behaviour of the retrieval pipeline.

## 13. Ablation Study and Experimental Limitations

A component-wise ablation study was defined to investigate the contribution of individual preprocessing and retrieval components.

The proposed experimental comparisons include:

- Raw images versus preprocessed images.
- Full preprocessing versus individual preprocessing operations.
- Different retrieval depths.
- Visual retrieval versus OCR-based retrieval.
- Visual retrieval versus hybrid OCR and embedding-based retrieval.

The planned evaluation criteria include Recall@1, Recall@5, MRR, precision and retrieval cost.

However, the available experimental record establishes the full-pipeline reference results only. It does not contain completed quantitative results for these individual ablation experiments.

Therefore, no performance improvements are attributed to individual preprocessing components without supporting experiments.

Other limitations include:

- The retrieval evaluation uses a relatively small set of 50 queries.
- Each query has one ground-truth page in the reported benchmark.
- Binary relevance evaluation is highly imbalanced.
- False-positive retrieval remains an important challenge.
- Final VLM answer correctness has not been independently benchmarked.
- The extended document-layout and structural-understanding modules require separate annotated evaluation.

## 14. Individual Contribution

**My primary contribution was on the visual retrieval, embedding implementation and experimental evaluation side of the project.**

I worked on the ColQwen2 implementation in Google Colab, particularly the process of converting handwritten document pages into multi-vector visual representations that could be used for similarity-based retrieval.

My work involved the following:

### 14.1 ColQwen2 Implementation

- Worked on implementing the ColQwen2 visual embedding pipeline for handwritten document pages.
- Explored how multi-vector representations capture different visual regions of a document rather than compressing an entire page into a single embedding.
- Worked with page-level embedding generation and the organization of the resulting representations.
- Helped establish the retrieval workflow in which natural-language questions are compared against stored document embeddings.

### 14.2 Embedding Generation and Storage

- Worked with the processed handwritten-page dataset and its embedding generation workflow.
- Organized the page representations into manageable shards.
- Worked with a batch size of 8 and a shard size of 100.
- Maintained the correspondence between individual page embeddings and their source image paths.
- Verified the availability of 1,942 page embeddings and their associated paths.
- Examined the variable-length nature of multi-vector representations and why individual page-level storage was necessary.

### 14.3 Retrieval Evaluation

I worked on evaluating how effectively the system could identify the correct handwritten page for a given natural-language query.

This involved analysing the ranked retrieval results and calculating:

- Recall@1.
- Recall@2.
- Recall@3.
- Recall@5.
- Mean Reciprocal Rank (MRR).

The evaluation covered 50 natural-language queries over 1,942 indexed page representations.

### 14.4 Statistical Analysis

An important part of my contribution was understanding and interpreting retrieval performance rather than relying only on a single accuracy figure.

I worked on:

- Calculating ranking-based retrieval metrics.
- Analysing ground-truth page positions.
- Constructing and interpreting the confusion matrix.
- Calculating precision, recall, F1-score, specificity, false-positive rate and false-negative rate.
- Investigating the effect of class imbalance on the reported accuracy.
- Comparing retrieval performance at different values of K.

### 14.5 Data Analysis and Visualisation

I also worked on presenting the experimental results in a more interpretable manner.

This included preparing visualisations for:

- Ground-truth rank distribution.
- Top-1 and Top-5 retrieval success.
- Confusion matrix analysis.
- Precision@K.
- Recall@K.
- Mean similarity scores across retrieval ranks.

These visualisations helped communicate the strengths and limitations of the retrieval system.

### 14.6 Research Documentation

I contributed to the statistical interpretation of the experimental results, preparation of the graphs and result analysis, and the documentation and manuscript preparation for the capstone report.

My focus was to ensure that the reported performance was supported by the experimental results and that the limitations of the evaluation were clearly communicated.

## 15. Web Application – Prashnottara

Prashnottara provides a user-facing interface for interacting with handwritten documents.

The application is organized around two primary interactions:

1. Uploading or selecting handwritten document images.
2. Entering natural-language questions about the uploaded material.

### Main Interface Features

- Document image upload.
- Drag-and-drop file selection.
- File preview and filename display.
- Question-entry interface.
- Document-focused question workflow.
- Integration points for image preprocessing, visual retrieval and answer generation.

### Workspace

The workspace allows users to select a handwritten document, preview it and enter a question about its contents.

<p align="center">
  <img src="assets/ui-workspace-document.jpeg" alt="Prashnottara document workspace" width="850"/>
</p>

### Document Upload

<p align="center">
  <img src="assets/ui-document-upload.jpeg" alt="Prashnottara upload interface" width="850"/>
</p>

### Answer and Evidence View

<p align="center">
  <img src="assets/ui-answer-result.jpeg" alt="Prashnottara answer and evidence interface" width="850"/>
</p>

The interface is designed to connect user interaction with the document processing, retrieval and question-answering workflow. The available application screenshots establish the upload and question-entry interface; they should not be treated as proof of a fully deployed live inference workflow.

## 16. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation and experimentation |
| Google Colab | Model implementation and experimental execution |
| OpenCV | Image preprocessing and enhancement |
| NumPy | Numerical and image-array operations |
| PyTorch | Deep-learning model execution |
| ColQwen2 | Visual document and query representations |
| Qwen2-VL | Vision-language backbone for visual document retrieval |
| Qwen-based VLM | Contextual answer generation |
| OCR / Pytesseract | Supporting text extraction and analysis |
| React | User interface |
| FastAPI | Backend API architecture |
| Qdrant | Vector storage and similarity search in the newer backend |
| Jina Embeddings v4 | Newer multimodal embedding implementation |
| Supabase | Authentication and processed-image storage in the newer backend |

**Implementation note:** The research experiments and the newer API implementation are separate stages of the project. The reported ColQwen2 evaluation results belong to the research implementation. Jina Embeddings v4, Qdrant, Supabase and the newer Gemini/Qwen3-VL backend configuration should not be interpreted as the technology configuration that produced those ColQwen2 results.

## 17. Future Improvements

Several directions can improve the system further:

1. **Retrieval Score Calibration:** Improve the relevance scoring process to reduce false-positive results without significantly affecting recall.
2. **Larger Evaluation Dataset:** Expand the query set and include multiple ground-truth pages where appropriate.
3. **OCR and Hybrid Baselines:** Compare visual retrieval against conventional OCR-based and hybrid retrieval approaches under a consistent evaluation protocol.
4. **Preprocessing Ablations:** Quantitatively measure the contribution of denoising, deblurring, deskewing and contrast enhancement.
5. **VLM Answer Evaluation:** Develop a separate benchmark for answer correctness, evidence grounding and handling of ambiguous handwriting.
6. **Structural Understanding:** Evaluate region classification, element segmentation, reading-order prediction and relationship extraction using appropriate annotations.
7. **Improved Reproducibility:** Record dataset versions, model revisions, preprocessing configurations, query lists, ground-truth identifiers and retrieval scoring parameters.

## 18. Conclusion

Prashnottara explores an alternative approach to handwritten document understanding by combining visual document retrieval with multimodal question answering.

Rather than relying exclusively on OCR and text-based indexing, the system uses multi-vector visual representations to retrieve relevant handwritten pages directly from natural-language questions.

The experimental evaluation demonstrated 52% Recall@1, 84% Recall@5 and an MRR of 0.6640 across 50 queries and 1,942 indexed page representations.

The additional binary relevance analysis highlighted the importance of evaluating precision alongside recall, particularly when dealing with highly imbalanced query-page pairs.

Beyond the implementation itself, the project provided an opportunity to work with multimodal embeddings, visual retrieval, similarity scoring, experimental evaluation and statistical interpretation.

The broader goal is to make large collections of handwritten information easier to search, understand and interact with while preserving the visual context in which that information was originally recorded.

---

**Project:** Prashnottara – Multimodal Retrieval and Question Answering for Handwritten Notes Using Visual Document Embeddings

**Institution:** VIT-AP University

**Project Guide:** Dr. Tauseef Khan

**Dataset:** ICDAR 2025 Handwritten Notes Understanding Challenge – NoTeS-Bank
