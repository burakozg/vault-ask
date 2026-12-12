# Open items (written 2026-11-25, updated 2026-12-03)

## vault-ask: finish verifying the index rebuild
- [x] Rebuild embedded: 11,787 chunks, 0 missing vectors (NAS, after restart). Now 13,733 chunks.
- [x] Deepfake and Entra ID questions through `/v1/chat/completions` (2026-12-03, on the
      Docker server): both answered in ~12 s with citations. They had been failing with HTTP 500
      because `google/gemini-2.5-flash` was retired on OpenRouter; generation is now
      `google/gemini-3.6-flash` ($0.75/$3.75 per M tokens, was $0.30/$2.50). Rerank stays on
      `gemini-2.5-flash-lite`, which still exists.
- [x] Merged-runt headings appear in chunk bodies: 2,881 of 13,733 chunks.
- [x] "Torn" notes: the only one still logged is an empty note in `10 raw/Agentic Coding/`
      ("When Should a Coding Agent Compact 287k API Calls Measured.md"), which the status page
      reports as the one human-owned empty note. The real note is indexed under `10 raw/Agentic/`.
      It is not a sync gap. Decision for the user: delete the empty stub.

## vault-ask: unpushed commit
- [x] `1e90695` is on `origin/move-to-docker-server`.

## DNS fallback (homelab-auth)
- [x] README updated, but the approach changed: a public secondary DNS server caused
      intermittent NXDOMAIN for the homelab names. Now the router is the only DNS server and
      forwards the homelab domain to dnsmasq (UniFi Forward Domain).
- [x] Outage test (2026-12-03): with dnsmasq stopped, internet lookups through the router kept
      working; homelab names failed until it was started again, and recovered within 1 s.
- [x] dnsmasq slow after a recreate: not seen (answered within 1 s after start/recreate).

## vault-ask: not yet measured (also in the README's open-questions section)
- [ ] Does having no overlap between chunks hurt retrieval?
- [ ] Is the per-note cap of 3 re-measured against graph expansion?
- [ ] What does rerank-on do to graph expansion?
