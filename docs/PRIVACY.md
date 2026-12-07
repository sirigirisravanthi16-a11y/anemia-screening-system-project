# Privacy — Web Inference

## Data handling
- Uploaded images are processed **entirely in memory** and discarded when the
  request completes. Nothing is written to disk, no uploads folder exists.
- No image contents are logged. Server logs contain only request metadata
  (endpoint, status) produced by the framework.
- No analytics, cookies, trackers, or third-party services are used.
- Uploaded images are **never** used for training, threshold tuning, or any
  model modification. The model is frozen and read-only.

## Collected information
- None by the application. No accounts, no PII, no forms.
- Standard server logs (IP, timestamp) may exist at the hosting layer; they
  are not used by the application and are not correlated with predictions.

## Source dataset note
The underlying research dataset (EYES-DEFY-ANEMIA) is licensed for research
use and is **not** redistributed with this project. Website uploads are not
added to any dataset.

## Retention
Default retention: zero. If a deployment operator adds temporary storage or
logging, they must delete it after inference and document it — the shipped
code contains no such storage.
