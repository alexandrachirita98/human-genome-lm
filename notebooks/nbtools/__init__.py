"""Small helpers shared by the dataset-discovery notebooks.

Nothing here is training code. These are the three things every discovery
notebook needs and that would otherwise be copy-pasted between them:

  http.py   retrying HTTP, HEAD probes, range requests, prefix streaming
  bigwig.py a bigWig reader that works over plain HTTP range requests

Importing from a module instead of repeating the code in each notebook keeps
the notebooks about the *data* rather than about plumbing, and means a fix
lands in one place.
"""
from .http import get_json, head, http_range, stream_gzip_prefix, retrying_urlopen
from .bigwig import RemoteBigWig

__all__ = ["get_json", "head", "http_range", "stream_gzip_prefix",
           "retrying_urlopen", "RemoteBigWig"]
