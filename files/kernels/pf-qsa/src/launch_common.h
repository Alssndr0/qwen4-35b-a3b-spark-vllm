// pf-qsa host-side helpers shared by the kernel units (included after the kernel source).
#pragma once
#include <cuda_runtime.h>

// Same as cake's binding (MakeFastDivmod): round-up multiplier, shift = ceil(log2(divisor)) - 1.
static CakeFastDivmod pf_make_divmod(int divisor) {
    if (divisor == 1) return CakeFastDivmod{1, 0u, 0u};
    unsigned int log2_ceil = 0;
    for (unsigned int value = (unsigned int)divisor - 1u; value != 0u; value >>= 1) ++log2_ceil;
    const unsigned long long power = 1ULL << (31u + log2_ceil);
    const unsigned int multiplier = (unsigned int)((power + (unsigned long long)divisor - 1ULL) / (unsigned long long)divisor);
    return CakeFastDivmod{divisor, multiplier, log2_ceil - 1u};
}
