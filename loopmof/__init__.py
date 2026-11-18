"""LoopMOF: a two-stage all-atom generative model for metal-organic frameworks.

Stage 1 (loopmof.stage1) is a small causal transformer that writes the composition and the cell. Stage 2
(loopmof.stage2) is a looped diffusion model that places the atoms and their bond graph in that cell.
"""
