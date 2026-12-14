---
status: accepted
---

# Recover training across cluster jobs and storage outages

Keep frequent pretraining resume checkpoints on shared cluster storage and copy verified checkpoints to independent storage at a coarser interval. Shared storage gives replacement jobs fast access to recent progress, while the independent copy preserves a recovery point through a shared-storage outage at a lower transfer and retention cost. Continue pretraining from the saved step and recover fine-tuning after each completed seed, where the head and metrics can be saved together.
