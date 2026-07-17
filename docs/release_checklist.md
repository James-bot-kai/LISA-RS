# Public-release checklist

The code repository can be tested independently of private paper metadata. Complete these items before publishing the final paper artifact:

- [x] Add the final paper title, author list, and affiliations to the README.
- [x] Add software citation metadata in `CITATION.cff`.
- [ ] Add the final venue, project page, paper URL, and published Spectral-LISA BibTeX.
- [ ] Publish checkpoint URLs and record file hashes.
- [ ] Add the final quantitative result/ablation tables and state which commit produced them.
- [ ] Confirm the public train/validation/test split manifests and dataset redistribution terms.
- [ ] Run one full-model GPU forward/backward smoke test from a clean environment.
- [ ] Run standalone inference from the released best checkpoint and compare metrics with the paper.
- [ ] Confirm copyright holder names in `NOTICE` and the Apache-2.0 release decision.
- [ ] Scan Git history and release artifacts for credentials, private paths, datasets, and unpublished weights.
