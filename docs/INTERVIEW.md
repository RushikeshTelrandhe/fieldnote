# Interview prep: Fieldnote

Short answers. Expand with the numbers in `PROGRESS.md`.

## Core concepts
**1. Why not caption every image and embed the captions?**
A caption is a lossy summary written before anyone knows the question. "Discharge pressure at 97 °F on the 75 °F curve" needs one point read off a chart, and a caption keeps the trend but drops that point. Fieldnote retrieves the pixels and lets the vision model read them with the question in hand.

**2. Early vs late fusion?**
- Early fusion: one joint embedding space for every modality, one index. Simple, but text-to-text quality suffers and score distributions clash.
- Late fusion: a specialist encoder and search per modality, merged afterwards. Needs a shared judge (here, a reranker). Fieldnote uses late fusion.

**3. Why can't you compare cosine scores across modalities?**
Each embedding space has its own score distribution: 0.3 in SigLIP space and 0.8 in bge space aren't comparable. Scores are min-max normalized within each modality, then fused with the cross-encoder logit.

**4. How do you prove the 15 visual questions need pixels?**
Text-only retrieval finds 0/15 of their evidence. The answers exist only in charts, tables, gauges and nameplates.

## Retrieval engineering
**5. Hardest retrieval bug?**
The text cross-encoder buried the right fault-code table, because every photo's metadata repeated "unit 27". Unit and model names are already hard filters, so the fix was to strip them from the rerank query.

**6. Why did SigLIP miss "What's the serial number of unit 13?"**
Its text tower was trained on captions, not questions. A generic rewrite to "an image of serial number" ranks all three nameplates first.

**7. How do you avoid overfitting those fixes?**
A held-out question set (different seed) that was never looked at while tuning. It scores the same 40/40.

**8. How do you resolve "unit 7"?**
A regex plus the asset registry gives unit → model. The model filters manual pages; the unit filters photos.

**9. What is the page-neighbour hop?**
A strong text hit on page 4 pulls in the figure on page 4. Prose often matches the question better than the chart it describes.

## Systems / latency
**10. Where did the latency go?**
The cross-encoder took 2.2 s on this CPU (about 70 GFLOPS). The fix: 12 candidates per modality, a 160-token cap and int8 quantization (rank correlation 0.988 with fp32). Retrieval p95 is now 1.45 s.

**11. Why Postgres/pgvector over Qdrant?**
One source of truth for files, chunks, vectors, jobs and the registry, with transactional ingest. Exact search is fast at about 20k chunks, and filters never starve the results the way filtered HNSW can.

**12. Why no HNSW index?**
At this scale an exact scan takes tens of ms with perfect recall. Add HNSW past about 1M chunks, with iterative scan for filtered queries.

**13. How does ingest scale and survive crashes?**
- Documents are claimed with `FOR UPDATE SKIP LOCKED`, so many workers can run safely.
- Anything left 'processing' is requeued on startup.
- Uploads are deduplicated by SHA-256.

**14. Why is Whisper in a subprocess?**
The server already holds the other models, and loading Whisper too causes bad_alloc on 8 GB. The subprocess frees its memory on exit, and the transcript is cached.

## Evaluation / product
**15. How is answer accuracy graded without an LLM judge?**
Exact ground truth from the generator, with numeric tolerances matched to chart gridline resolution; strings and keywords are normalized.

**16. Is the caption baseline fair?**
Yes:
- the same Claude model writes the captions
- the caption prompt asks for visible text and values
- captions get the same context string the real system uses
The only difference is captions instead of pixels.

**17. How does the tech verify an answer?**
Every citation carries the page number plus a crop of the exact region, or a timestamped audio clip.

**18. What would you do with a GPU?**
- a multimodal reranker (e.g. jina-reranker-m0) or ColPali-style page embeddings
- a larger Whisper model
- SigLIP at higher resolution

**19. Biggest risk with real data?**
Real roof photos are messier than the procedural ones, and entity resolution beyond "unit N" ("the kitchen unit") isn't handled.

**20. Why synthetic data?**
No real data was available. A synthetic corpus also gives exact ground truth and guarantees which modality holds each fact, which is what makes the "needs pixels" claim measurable.
