# E246 · Replicate exact CUDA graph replay on RTX PRO 6000

E244's L4 capture preserved the eight paired initial losses, gradients and optimizer states for both identity and the key-shaped ModernDecoder, and the checked states after six more 32-update blocks. Median savings were 5.97% and 4.91%, respectively. Replicate the exact generated experiment on one Joel RTX PRO 6000 Blackwell Server Edition with the same PyTorch 2.8, CUDA 12.8, BF16, Flash input shapes, seeds and source code. No natural source or trained weights.

Authenticate the original E244 code before importing it. Only the allowed GPU name and output provenance change. Run the same exact-state and 5% median timing gates separately on RTX. Report RTX and L4 within-device paired comparisons. Cross-device absolute time is descriptive and can depend on host hardware and cluster runtime. Compare direction and absence of exactness changes. No pooled timing, device-independent guarantee, or native-quality extrapolation.
