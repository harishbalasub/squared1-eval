# Graph learning for robotic assembly

CS224W HTML blog, updated December 10, 2026. The HTML edition is the primary reading version.

- [Standalone HTML blog](../blog/Graph_Learning_for_Robotic_Assembly.html): download this one file and open it in a browser; its styling, figures, and equations are embedded.
- [HTML with separate assets](article.html): open locally with `article.css` and `assets/` alongside it.
- [Editable Google Doc](https://docs.google.com/document/d/1Z47YYpn_I2sZCYWxVKY6qDXpgsb-oiwZA-rzmVk6E7A/edit)
- [Document snapshot](Graph_Learning_for_Robotic_Assembly.docx): exported from the styled Google Doc.
- [Companion Google Colab](https://colab.research.google.com/github/harishbalasub/squared1-eval/blob/main/publication/colab/Graph_JEPA_MimicGen.ipynb)

The HTML restores the original blog’s full-width teal header, section navigation, spacious layout, shaded monospace code boxes with syntax highlighting, and typeset equations. The imitation and latent-planning tables place models side by side, with mean ± SD and min–max columns; neither includes a variance column. Equations are high-resolution images in the Google Doc and DOCX, and vector SVGs in HTML; their LaTeX sources are retained in `article.json`. Prose, tables, and code remain editable. Google Docs edits do not automatically sync to GitHub.

Interactive recordings appear only in the companion notebook. Run its two visualization cells to activate the original playback buttons, timelines, synchronized views, and graph-node selection. The player files are in `../colab/assets/`. No visualization section or animation preview appears in the article.

## Evidence and scope

The policy results cover seeds 101–110, three models, and scene sets A–F, each with 100 scenes. The article maps these neutral labels to exact reset identifiers. Sets A–C were used during model selection; sets D–F were held out from that process. Statistics are regenerated from `data/policy_by_seed.csv`; raw records retain their original machine identifiers for traceability. The all-set aggregate averages the six sets within each training seed, then summarizes the ten seed averages.

The forecasting results cover five training seeds and a separate four-node model, not the 16-node policy. The notebook loads recorded inputs from `../colab/assets/recorded_excerpt.npz` (downloaded automatically from GitHub if needed) and embeds the result records. All 18 code cells passed locally with outputs retained, including the two interactive player outputs. A hosted Colab session was not used for validation. The tutorial models are newly initialized and do not reproduce the full simulator training run.

The Google Doc was edited in place and its result tables also use the side-by-side model layout. The DOCX is an exported snapshot. The HTML was checked for complete image assets, section and citation targets, faithful result values, boxed code, and absence of the visualization section. Google Docs and Medium do not preserve the HTML stylesheet automatically.

To rebuild both HTML editions, run `python3 build_html.py` in this directory; it reads `article.json`, `article.css`, and the figure assets.

The notebook recordings use unclipped checkpoints and are labeled separately from the clipped evaluation. The planner scores seven action candidates (nominal plus six translation neighbors); eight refers to demonstration targets.

## Source workflows

- Policies and planner: this repository; the gradient-clipping and ten-seed extension is in [pull request 1](https://github.com/harishbalasub/squared1-eval/pull/1).
- Forecasting: [RobotDynamics-CS224W-Stanford](https://github.com/Quinten-Wu504/RobotDynamics-CS224W-Stanford), `publication/final_project/artifacts` and `scripts/run_square_forecast.sh`.

## Preparing the Medium draft

Medium will use its own typography and spacing. Re-upload the equation PNGs from `assets/` to preserve mathematical layout; the SVG and LaTeX sources remain available for future edits. Re-create code blocks with their indentation intact. Wide numeric tables may need readable images or smaller tables, with CSV links for accessible data. Check figure captions, citations, links, and mobile layout after transfer. Keep the Colab link for the interactive recordings.

Medium documentation: [story editor and mathematics](https://help.medium.com/hc/en-us/articles/215194537-Using-the-story-editor), [supported embeds](https://help.medium.com/hc/en-us/articles/214981378-Using-embeds), [image support](https://help.medium.com/hc/en-us/articles/215679797-Using-images).
