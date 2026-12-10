# Graph learning for robotic assembly

Consolidated CS224W blog, updated December 10, 2026.

- [Editable Google Doc](https://docs.google.com/document/d/1Z47YYpn_I2sZCYWxVKY6qDXpgsb-oiwZA-rzmVk6E7A/edit)
- [Editable document source](Graph_Learning_for_Robotic_Assembly.docx)
- [Companion Google Colab](https://colab.research.google.com/github/harishbalasub/squared1-eval/blob/main/publication/colab/Graph_JEPA_MimicGen.ipynb)
- [Portable article HTML](article.html): download this directory and open locally to display figures and animated previews.
- [Media bundle](media_bundle.zip): paired animations and interactive playback files for the visualization section.

The document source and HTML are snapshots. Edits made later in Google Docs do not automatically sync to GitHub.

## Evidence and scope

The policy results cover seeds 101–110, three models, and six sets of 100 scenes. Statistics are regenerated from `data/policy_by_seed.csv`. The all-six aggregate first averages the six sets within each training seed, then summarizes the ten seed averages. The forecasting results cover five training seeds and a separate four-node model, not the 16-node policy. The notebook embeds the recorded inputs and result records; it does not require the older `colab_bundle.zip`.

All 16 notebook code cells passed locally with outputs retained. They demonstrate PyTorch Geometric aggregation, node-wise recurrence, Gaussian mixture behavior cloning, clipping, sliced variance regularization and candidate scoring. Newly initialized teaching weights are separate from the recorded simulator results. A hosted Colab execution was not part of this validation.

The document was rendered and all 12 pages were visually checked before native Google Docs import. The imported document was checked for six images, six tables, latest results, and the Colab hyperlink.

The archived visualizations use earlier unclipped checkpoints; their captions distinguish them from the current clipped evaluation. The planner scores seven action candidates (nominal plus six translation neighbors); eight refers to demonstration targets.

## Source workflows

- Policies and planner: this repository; the gradient-clipping and ten-seed extension is in [pull request 1](https://github.com/harishbalasub/squared1-eval/pull/1).
- Forecasting: [RobotDynamics-CS224W-Stanford](https://github.com/Quinten-Wu504/RobotDynamics-CS224W-Stanford), `publication/final_project/artifacts` and `scripts/run_square_forecast.sh`.

## Preparing the Medium draft

Google Docs layout is not a Medium template. Check equation symbols and subscripts after transfer; preserve code indentation in code blocks. Wide numerical tables may need readable images or shorter layouts, with CSV data linked for accessibility. Re-upload the original figure files and paired GIFs from `assets/`. The interactive HTML playbacks require external links; they will not become live visualizations merely by pasting the document. Check captions, reference links, headings and mobile layout before publication. The Google Doc contains static previews; the portable HTML uses animated GIF previews.

Medium documentation: [story editor and mathematics](https://help.medium.com/hc/en-us/articles/215194537-Using-the-story-editor), [supported embeds](https://help.medium.com/hc/en-us/articles/214981378-Using-embeds), [image and GIF support](https://help.medium.com/hc/en-us/articles/215679797-Using-images).
