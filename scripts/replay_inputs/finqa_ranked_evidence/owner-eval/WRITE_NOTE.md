# Numeric receipt write fix

The first native attempt completed the frozen calculations but stopped with a JSON serialization type error while writing a scalar count. Its partial output is not used. Convert the five seed flags to Python booleans before summing, and serialize before opening an exclusive output path. Rerun the identical input, comparison and inference policies to a fresh path. No outcome or rule selection depends on the write attempt.
