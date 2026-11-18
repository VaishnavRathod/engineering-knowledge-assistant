# Engineering Knowledge Assistant
## Problem statement 
Engineers often need to search technical manuals, standard operating procedures (SOPs), equipment documentation, maintenance records and research papers. Keyword search can miss relevant passages, while a general-purpose LLM may produce answers that are not supported by the documents.

Build an Engineering Knowledge Assistant that:
1. Accepts engineering documents.
2. Extracts and cleans their text.
3. Splits content into searchable chunks while preserving useful
   metadata.
4. Generates embeddings and indexes the chunks.
5. Retrieves relevant evidence for a user's question.
6. Generates an answer grounded in the retrieved evidence.
7. Displays citations that identify the source document and
   page/section where possible.
8. Refuses or clearly qualifies an answer when the documents do not
   contain enough evidence.
9. Measures retrieval and answer quality using a small, human-reviewed
   evaluation set.
