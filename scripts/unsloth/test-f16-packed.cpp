// Default F16 / BF16 kernel per CPU (ggml-patches/0088), from CPUID values, so no such CPU is needed.
#include "f16-packed.h"
#include <cstdio>
#include <cstring>

int main() {
    const struct {
        const char * name, * vendor;
        unsigned family, model;
        bool gcc, cl;
    } cpus[] = {
        { "Zen 2 EPYC",         "AuthenticAMD", 0x17, 0x31, true,  false },
        { "Zen 2 Ryzen",        "AuthenticAMD", 0x17, 0x71, true,  false },
        { "Zen 3",              "AuthenticAMD", 0x19, 0x01, true,  true  },
        { "Zen 4",              "AuthenticAMD", 0x19, 0x11, true,  true  },
        { "Zen 5 EPYC",         "AuthenticAMD", 0x1a, 0x11, true,  true  },
        { "Zen 5 Ryzen AI Max", "AuthenticAMD", 0x1a, 0x70, true,  true  },
        { "Broadwell Xeon",     "GenuineIntel", 0x06, 0x4f, true,  false },
        { "Emerald Rapids",     "GenuineIntel", 0x06, 0xcf, true,  true  },
        { "Core 12th gen",      "GenuineIntel", 0x06, 0x97, true,  false },
        { "Core 13th / 14th gen","GenuineIntel", 0x06, 0xb7, true,  false },
        { "Core i5-14400F",     "GenuineIntel", 0x06, 0xbf, true,  false },
        { "Zen",                "AuthenticAMD", 0x17, 0x01, false, false },
        { "Zen 2 laptop",       "AuthenticAMD", 0x17, 0x60, false, false },
        { "Zen 6",              "AuthenticAMD", 0x1a, 0x50, false, false },
        { "Atom N100",          "GenuineIntel", 0x06, 0xbe, false, false },
        { "Meteor Lake",        "GenuineIntel", 0x06, 0xaa, false, false },
        { "Haswell",            "GenuineIntel", 0x06, 0x3c, false, false },
        { "Skylake Xeon",       "GenuineIntel", 0x06, 0x55, false, false },
        { "Ice Lake Xeon",      "GenuineIntel", 0x06, 0x6a, false, false },
        { "unknown vendor",     "HygonGenuine", 0x19, 0x01, false, false },
    };
    int bad = 0;
    for (const auto & c : cpus) {
        unsigned leaf0[4] = { 1, 0, 0, 0 };
        memcpy(&leaf0[1], c.vendor, 4);
        memcpy(&leaf0[3], c.vendor + 4, 4);
        memcpy(&leaf0[2], c.vendor + 8, 4);
        const unsigned family = c.family > 0xf ? 0xf00 | (c.family - 0xf) << 20 : c.family << 8;
        const unsigned leaf1  = family | (c.model & 0xf) << 4 | (c.model >> 4) << 16;
        const bool ok = ggml_cpu_f16_packed_default(leaf0, leaf1, false) == c.gcc && ggml_cpu_f16_packed_default(leaf0, leaf1, true) == c.cl;
        printf("%-4s %s\n", ok ? "ok" : "FAIL", c.name);
        bad += !ok;
    }
    return bad != 0;
}
