# E228 · Repeat the exact shared projection search on L4

The separately registered L4 calculation uses CUDA 12.8.1, K4096 by N1024, 160 and 256 matrix rows, and the same generated fixtures and search policy as the RTX PRO 6000 study. The L4 accepts all **14** returned descriptors on both shapes. **Six** preserve all retained BF16 bits in the compact, wider prefix and wider relocated layouts, including the exact sentinel and repeat controls. The L4 selects its own first exact descriptor. [Complete generated and device evidence](receipts/inherited-l4-summary.json) · [Original RTX study](../lambada_vendor_shared_projection/README.md)

With that single explicit L4 descriptor, compact, wider prefix and wider relocated timing is **27.75, 52.02 and 52.53 µs**. The paired width-only ratio is **1.876×**, with compact faster in **12/12** timing blocks. It passes the **1.10×** and **9/12** gates. The independently selected default pair fails the exactness control, leaving that timing comparison unavailable. Exactness is within each hardware and descriptor. These times concern one generated projection. [Matched calculation and decision](receipts/summary.json)

Job **53754668** runs the generated GPU program and its original verifier successfully. The supplemental summary step exits because it references an incorrect lock filename. A one-line offline amendment points at the already authenticated device lock, with all numerical thresholds and arithmetic unchanged. The archive preserves the unmodified source, failed closeout status and exact verified event rows. [Original run status](receipts/process-status.txt) · [Absolute Slurm record](receipts/slurm-accounting.txt)

```sh
shasum -a 256 -c SHA256SUMS
work=$(mktemp -d)
python3 -B source/adapt_device.py --ancestor source/ancestor-e218 --output "$work/derived"
python3 -B "$work/derived/verify_receipt.py" --receipt receipts/experiment.jsonl --output "$work/inherited.json"
cmp "$work/inherited.json" receipts/inherited-l4-summary.json
python3 -B source/summarize_repaired_e228.py --inherited-summary "$work/inherited.json" --output "$work/summary.json"
cmp "$work/summary.json" receipts/summary.json
```
