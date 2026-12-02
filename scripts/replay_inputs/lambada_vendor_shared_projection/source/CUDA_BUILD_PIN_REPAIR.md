# E218 · Authenticate the deployed compiler build

Job 53750759 stopped before host or device compilation. It created its run directory and wrote no experiment bytes. The official HiPerGator CUDA 12.8.1 module reports nvcc V12.8.93, and GCC reports 12.2.0. The launcher initially compared the nvcc build string with V12.8.90. This correction updates that one exact build check. The source fixture, CUDA operations, heuristic scope, timing rules and reported endpoints are byte-for-byte unchanged.
