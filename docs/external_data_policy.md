# External data policy

External datasets are validation-only until a source-specific benchmark has been completed. Each source remains in its own directory and receives its own manifest. Every retained row records the source URL, license, version, attribution/access date, file hash, raw label, and any defensible ten-class mapping.

Unsupported or ambiguous labels are recorded as `ood_or_excluded`; they are never silently coerced into a ScalpTrack class. Evaluation must be grouped by patient, case, contributor, article, or source page whenever that grouping is available. No group may cross an evaluation boundary, and external images must not be copied into training directories as part of ingestion.
