## Parsing check (day 3)
- Extracted text from all 13 PDFs with PyMuPDF, page by page.
- Read the output for several documents: text order, headers/footers, tables.
- Result: no scanned pages, text looks clean.


## For text based search BM25 is used instead of elasticsearch or openseach as the data set is small 
-add Elasticsearch or OpenSearch as an optional experiment
-As of now BM25 is used for keyword-based ranking algorithm

## Retrieval baseline (day 5)
Q: Can I convert paddy land to build a house?
- Right Act retrieved; section 3 at rank 2 (section strategy).
- Section 9 (residential building, 10/5 cents) not in top 5 in either strategy.
- A derived document ranked above the primary source; compilation notes were being embedded (fixed).
- Merged chunks carry the first section's label (e.g. 3A contains 3A, 4, 5).
- Plain wording ("convert", "house") vs legal wording ("reclamation", "residential building").
Plan: hybrid search, reranking, query rewriting in week 2.

## Some wrong words come from my compiled PDF

"Removed compilation notes from the text, switched fixed chunks to whole-word cuts. Results look cleaner; section 9 retrieval still to check.

- Footnotes ("Subs. by s. 37, ibid.", "IndiaCode") and fee-slab tables from India Code PDFs are being embedded and appear as low-score noise in irrelevant queries. Consider stripping footnote lines.

Row 3 is still a TODO, waiting for the fair value rules PDF.
