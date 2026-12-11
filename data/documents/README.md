# Public Document Collection

This directory contains **genuine, publicly accessible official documentation and peer-reviewed/preprint research papers** on Python programming, data science, and machine learning. No document content or source URL has been fabricated.

## Included Documents

| Document ID | File | Title | Source / Organization | URL |
|---|---|---|---|---|
| `pep8_style_guide` | `pep8_style_guide.txt` | PEP 8 – Style Guide for Python Code | Python Software Foundation | https://raw.githubusercontent.com/python/peps/main/peps/pep-0008.rst |
| `pep20_zen_of_python` | `pep20_zen_of_python.txt` | PEP 20 – The Zen of Python | Python Software Foundation | https://raw.githubusercontent.com/python/peps/main/peps/pep-0020.rst |
| `pep484_type_hints` | `pep484_type_hints.txt` | PEP 484 – Type Hints | Python Software Foundation | https://raw.githubusercontent.com/python/peps/main/peps/pep-0484.rst |
| `numpy_quickstart` | `numpy_quickstart.txt` | NumPy Quickstart Tutorial | NumPy Developers | https://raw.githubusercontent.com/numpy/numpy/main/doc/source/user/quickstart.rst |
| `pandas_10min` | `pandas_10min.txt` | 10 Minutes to pandas | pandas Development Team | https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/source/user_guide/10min.rst |
| `scikit_learn_paper` | `scikit_learn_paper.pdf` | Scikit-learn: Machine Learning in Python | Pedregosa et al. (JMLR 2011 / arXiv) | https://arxiv.org/pdf/1201.0490 |
| `rag_lewis_2020` | `rag_lewis_2020.pdf` | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | Lewis et al. (NeurIPS 2020 / arXiv) | https://arxiv.org/pdf/2005.11401 |

## Adding New Documents

You can add any `.pdf`, `.txt`, or `.docx` file directly into `data/documents/` (or upload it via the **Document Management** page in the Streamlit dashboard) and rebuild the vector index. No source code changes are required. Optionally, add an entry to `metadata.json` to attach a custom `doc_id`, `title`, and `source_url`.
