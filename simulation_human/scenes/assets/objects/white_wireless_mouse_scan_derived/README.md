# Mouse Without External Cable · Scan-Derived Modification

Source: [Google Scanned Objects scan](https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models/Razer_Taipan_White_Ambidextrous_Gaming_Mouse), CC BY 4.0. See source.json for attribution, source-file hashes, and changes. This model retains the scanned body/texture but removes the cable and seals its outlet; it is not a scan of an actual wireless product.

Load model.glb (embedded textures), metres, Z up, bottom Z=0; dimensions [31.37, 60.57, 19.2] mm. collision.obj is a convex hull; fit_envelope.obj is a conservative bounding box for drawer-fit testing.

![Actual SAPIEN preview corresponding to model and collision assets](preview.png)

Reproduction: original prepare_mouse.py, preserved with historical source material in an external repository backup, not a runtime dependency. Preview: `preview.png`.
