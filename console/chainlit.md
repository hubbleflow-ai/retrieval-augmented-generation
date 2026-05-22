# MakeMyTrip RAG Console — Session 3

Welcome to the **Failure-Driven RAG** demo console.

This two-pane console runs the Session 3 pipelines over the MakeMyTrip
customer-support corpus. Ask a support question, or click one of the
**canned queries** below to run an engineered failure case.

- **Pipeline switcher** — open chat settings (⚙️) to move along the rebuild
  ladder: **B0_naive → B1_structured → B2_query_transform → B3_hybrid_metadata
  → B4_reranked → B5_full**.
- **Retrieval trace** — every answer comes with a side panel showing exactly
  which chunks were retrieved, their scores, and the retriever that found them.

The console opens on **B0_naive**. Run a canned query, watch it fail, then
switch pipelines up the ladder and watch the rebuild fix it.
