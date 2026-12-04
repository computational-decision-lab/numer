# Dependency Graph

```mermaid
flowchart TD
  A[Unity v6 raw snapshot] --> G[Data governance + manifest]
  B[SEC EDGAR raw filings] --> G
  C[Historical ticker/CIK mapping] --> F[PIT Feature Store]
  G --> F
  F --> H[Unity historical feature factory]
  F --> I[SEC fundamental feature factory]
  H --> J[Core models: Ridge / LightGBM / MLP]
  I --> K[SEC satellite models]
  J --> L[OOF Prediction Store]
  K --> L
  L --> M[Incremental contribution + fixed blend]
  L --> N[OOF-only meta ensemble]
  M --> S[Official scoring adapter]
  N --> S
  S --> Q[NCORR / NMMC / Neutral Churn / diagnostics]
  Q --> R[Research registry and consumed-period gate]
  J --> U[Hosted Unity Core bundle]
  M --> V[Hybrid dry-run bundle]
  U --> W[Golden runtime validation]
  V --> X[External submission adapter, manual approval]
  W --> Y[Live scorecard]
  X --> Y
  Y --> R
```

The graph is a modular monolith. It does not imply a microservice deployment. The scoring adapter is intentionally downstream of the active round contract because exact NMMC/Neutral Churn inputs are not currently available in the local snapshot.
