# Saved RGB-D Filtering Regression

Public RGB-D and model-predicted masks from campaign_20261020T072141Z, with provenance and hashes retained in manifest.json: the same black bowl in original/changed poses, a turquoise bowl from a genuinely different model, and a different asset, red mug. These are not oracle masks or new physical acceptance evidence for this round.

Tests explicitly inject one distant isolated pixel and check that cleanup returns to the original input's cleaned result. Original predicted masks may themselves be incorrect; these tests demonstrate filtering behavior on the inputs and usability under three kinds of variation, not perfect semantic recognition or complete action success.
