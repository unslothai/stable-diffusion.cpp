// Winograd F(4, 3) in one direction, interpolation points 0, +-1/sqrt(2), +-sqrt(2) and infinity. In FP16 their error is
// about half that of the usual 0, +-1, +-2. The input rows are scaled to an absolute sum of one, so that a transformed
// value is never larger than its largest input. The output transform takes that back.
// scripts/unsloth/test-vulkan-video-vae.cpp includes this file too, with float for vec4.

#define WINO_INPUT(d0, d1, d2, d3, d4, d5)                             \
    {                                                                  \
        const vec4 zero  = 0.222222222 * (d0 + d4) - 0.555555556 * d2; \
        const vec4 even1 = 0.390524292 * d2 - 0.195262146 * d4;        \
        const vec4 odd1  = 0.276142375 * d1 - 0.138071187 * d3;        \
        const vec4 even2 = 0.276142375 * d4 - 0.138071187 * d2;        \
        const vec4 odd2  = 0.390524292 * d3 - 0.195262146 * d1;        \
        const vec4 last  = 0.222222222 * (d1 + d5) - 0.555555556 * d3; \
        d0               = zero;                                       \
        d1               = even1 + odd1;                               \
        d2               = even1 - odd1;                               \
        d3               = even2 + odd2;                               \
        d4               = even2 - odd2;                               \
        d5               = last;                                       \
    }

#define WINO_KERNEL(g0, g1, g2, o0, o1, o2, o3, o4, o5) \
    {                                                   \
        const vec4 odd = 0.707106781 * g1;              \
        o0             = g0;                            \
        o1             = g0 + 0.5 * g2 + odd;           \
        o2             = g0 + 0.5 * g2 - odd;           \
        o3             = 0.5 * g0 + g2 + odd;           \
        o4             = 0.5 * g0 + g2 - odd;           \
        o5             = g2;                            \
    }

// Leaves the four results in m0 to m3.
#define WINO_OUTPUT(m0, m1, m2, m3, m4, m5)                                            \
    {                                                                                  \
        const vec4 even1 = m1 + m2, odd1 = m1 - m2, even2 = m3 + m4, odd2 = m3 - m4;   \
        m0               = 4.5 * m0 + 3.414213562 * even1 + 1.207106781 * even2;       \
        m1               = 2.414213562 * odd1 + 1.707106781 * odd2;                    \
        m2               = 1.707106781 * even1 + 2.414213562 * even2;                  \
        m3               = 1.207106781 * odd1 + 3.414213562 * odd2 + 4.5 * m5;         \
    }
