# Matched salience repair: startup checks passed

Two fresh training runs use an identical serialized initial state and preserved historical77cd basis. Epoch1 records match exactly across all214source exposures:initial hash,shuffle,dual-view perturbation pixels,Flow Gaussian noise,and Flow time. Both saved epoch1 checkpoints and proceeded. Thirty-epoch training and200episode four-arm evaluation are not yet complete.

The repaired comparison is fresh salience versus fresh unweighted. Historical871 remains an additional contemporary evaluation reference. No method improvement is claimed.

Further diagnostic:reconstructing the old-style initialization twice in the current environment gives the same learned-parameter hash1cdc6f34...,so current initialization is repeatable. Exact historical epoch1 replay still fails;historical initial/shuffle streams were not archived,so its unique cause remains unresolved. This evidence does not support simply attributing failure to an ineffective seed. Failed-v1 evidence is retained.

The independent raw audit was tested on a valid four-arm fixture and a deliberately corrupted action;valid data pass and corruption raises an assertion. The source/runtime algorithm and deployed SOH module are unchanged.
