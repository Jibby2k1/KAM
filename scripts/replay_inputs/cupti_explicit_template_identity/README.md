# Explicit CUDA graph template clone and source-node identity

The physical L4 check uses explicit Driver copies and enumerates the original template and an explicit clone through typed Driver API calls. The host maps both cloned kernel roles and their edge exactly. Clone resource events total one graph and two nodes. Instantiation reports two nodes and one executable. The previous scope's 16 copy joins and eight launches reproduce, including the generated endpoints. [Source and verifier](source/PROSPECTIVE_E372.md) · [CPU aggregate](compile/aggregate.json) · [Physical aggregate](physical/aggregate.json)

All **16** device kernel activity node IDs evade both typed template-node sets. The registered exact source-node join stops, with zero of eight launches having both source nodes identified. The verifier uses the installed CUDA 12.8 and CUPTI ABI and makes no attribution from names, grid shapes or timing. The resource callback payload remains opaque. The L4 result bounds this provenance method to direct staging copies and executable launches on the measured stack. [Toolchain](physical/toolchain.safe.json) · [Prior copy experiment](../cupti_direct_copy_links/README.md)

HPG CPU job 53819852 and L4 job 53820331 completed. Only aggregate fixture and toolchain receipts are included.
