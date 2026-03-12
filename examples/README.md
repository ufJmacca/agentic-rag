# Examples

This directory contains the handoff examples referenced from the repository
README.

- `sql_only.json`: fixture-backed SQL route with A2UI table and chart payloads.
- `vector_only.json`: fixture-backed narrative route with filing citations only.
- `hybrid.json`: fixture-backed hybrid route that combines SQL, retrieval, audit,
  and grounded mismatch detection.
- `clarification_required.json`: ambiguity path that asks for a missing company.
- `unsupported.json`: refusal path for direct investment advice.
- `mismatch.json`: grounded-response contract example reused from the shipped
  golden fixture.
