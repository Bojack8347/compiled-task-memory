# Validation of this anonymous snapshot

- Main paper: 32 pages including references and Appendices A–F; scientific text ends on page 9. Dataset-level quality, deployment and coverage results are in D–F. Separate supplement: 11 pages, Sections S1–S3.
- All 34 table blocks and six figure blocks from the preceding two-PDF version are preserved exactly once and are byte-identical. Fifteen dataset-result/cohort tables and the regression effect figure now appear in the main PDF. Abstract, scientific claims, contributions and conclusion are unchanged; scientific-text edits only route references.
- Document checks verify stable companion-PDF references and reject undefined references, duplicate labels and overfull boxes. New appendix pages 20 and 29 were visually inspected.
- The experimental code and numerical ledgers are unchanged. The numerical reproduction script and 29 CPU tests passed on that code before this editorial revision. The refreshed package is checked from a fresh Git-bundle clone for manifest integrity, headline statistics and document builds.
- Known local identifiers and common credential patterns are checked in distributed text, PDF text/metadata and archived source members. No credentials, virtual environments, raw dataset caches or pretrained weights are distributed.

Full GPU benchmarks were not rerun. See REPRODUCING.md for aggregate reproduction and original-artifact audit requirements.
