# Pinned stopwords-iso lists

English and Indonesian JSON lists are vendored from exact Git commits recorded
in `sources.json`, alongside SHA-256 checksums and source counts. Upstream files
are preserved unchanged. Both repositories have identical MIT notices, included
once in LICENSE.txt; the notice covers both vendored lists. Runtime loading is local; no Node, pnpm, network or new Python
dependency is needed.

`reviewer_matching/stopwords.py` validates and casefolds both lists, then removes
explicit protected negations and technical abbreviations. Method identifier:
`stopwords_iso_en_id_protected_v1`. This is a broader list than the old curated
function-word filter; ranking may change. More stop words does not establish
better accuracy. Review domain-specific exclusions before research evaluation.

Applies only to TF-IDF tokenization of query and publication text. Do not apply
this preprocessing to E5 input. Numeric tokens are not removed unless explicitly
present in the source lists; protected words remain available to the tokenizer.

Tests/server were not run by the agent, as requested. Restart the development
server and use a new Studio thread. Check report.method.stop_words and inspect
both scores and publication evidence. Historical reports are not regenerated.
